from __future__ import annotations
import os
import sys
import copy
from typing import Any, Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as tv_transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RDED_DIR = os.path.join(PROJECT_ROOT, "RDED")
for extra in (PROJECT_ROOT, RDED_DIR):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from .er import Er
from utils.buffer import Buffer
from utils.protected_buffer import ProtectedBuffer
from utils.augmentations import apply_transform
from validation.utils import ShufflePatches
from argparse import Namespace
from cl_utils.rded_adapter import RDEDDistiller


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_TINYIMG_RDED_TO_MAMMOTH = [
    32, 139, 171, 142, 187, 2, 68, 195, 193, 131, 127, 28, 98, 44, 35, 145, 191,
    47, 168, 126, 125, 118, 0, 192, 109, 198, 92, 53, 179, 122, 151, 85, 56, 15,
    196, 22, 152, 46, 63, 27, 181, 21, 45, 9, 58, 135, 188, 149, 41, 137, 73, 42,
    103, 178, 141, 1, 197, 55, 128, 105, 194, 113, 163, 59, 121, 67, 30, 11, 12,
    81, 87, 160, 76, 52, 60, 164, 36, 120, 26, 165, 84, 123, 150, 106, 83, 97, 104,
    38, 96, 19, 133, 110, 138, 71, 13, 174, 136, 144, 130, 82, 16, 48, 33, 95, 169,
    43, 86, 185, 111, 173, 89, 148, 156, 37, 116, 20, 23, 153, 172, 157, 49, 180,
    167, 90, 79, 7, 175, 129, 143, 147, 154, 31, 140, 66, 62, 25, 158, 155, 114,
    162, 102, 8, 74, 177, 161, 65, 93, 70, 146, 186, 101, 18, 166, 99, 100, 78, 77,
    94, 51, 54, 4, 10, 159, 107, 14, 17, 91, 182, 170, 119, 189, 88, 112, 176, 6,
    50, 132, 5, 134, 69, 39, 40, 24, 3, 34, 61, 124, 72, 184, 64, 80, 117, 190,
    108, 29, 199, 115, 75, 183, 57
]
_TINYIMG_MAMMOTH_TO_RDED = [0] * 200
for _idx_rded, _idx_mammoth in enumerate(_TINYIMG_RDED_TO_MAMMOTH):
    _TINYIMG_MAMMOTH_TO_RDED[_idx_mammoth] = _idx_rded


class _DatasetNormToImageNetNorm(nn.Module):
    """
    Converts inputs normalized with dataset (mean/std) into ImageNet-normalized space.
    This is used to keep Mammoth loaders (e.g., CIFAR mean/std) compatible with
    the official RDED teacher checkpoints (trained with ImageNet normalization).
    """

    def __init__(self, src_mean, src_std):
        super().__init__()
        self.register_buffer("src_mean", torch.tensor(src_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("src_std", torch.tensor(src_std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("dst_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("dst_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.size(1) != 3:
            return x
        if not x.dtype.is_floating_point:
            x = x.float()
        x_raw = x * self.src_std + self.src_mean
        return (x_raw - self.dst_mean) / self.dst_std

class _TeacherWithRaw(nn.Module):
    def __init__(self, model: nn.Module, permute: Optional[nn.Module] = None):
        super().__init__()
        self.model = model
        self.permute = permute

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if self.permute is not None:
            out = self.permute(out)
        return out


class _LogitPermute(nn.Module):
    """
    Reorders class dimension of logits according to a provided permutation.
    """

    def __init__(self, perm: torch.Tensor):
        super().__init__()
        self.register_buffer("perm", perm.view(-1).long())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() >= 2 and x.size(1) == self.perm.numel():
            return x[:, self.perm, ...]
        return x


class _RDEDLogitBiasWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("logit_bias", torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if out.dim() == 2 and self.logit_bias.numel() == out.size(1):
            out = out + self.logit_bias.to(device=out.device, dtype=out.dtype)
        return out

    def forward_unbiased(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "features"):
            return self.model.features(x)
        return self.model(x)

    def set_logit_bias(self, bias: torch.Tensor) -> None:
        self.logit_bias = bias.detach().clone()




class _CurrentModelRDEDScorer(nn.Module):

    def __init__(self, model: nn.Module, dataset_mean=None, dataset_std=None, output_perm=None):
        super().__init__()
        self.model = model
        self.register_buffer("im_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        if dataset_mean is not None and dataset_std is not None:
            self.register_buffer("ds_mean", torch.tensor(dataset_mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("ds_std", torch.tensor(dataset_std, dtype=torch.float32).view(1, 3, 1, 1))
        else:
            self.ds_mean = None
            self.ds_std = None

        if output_perm is not None:
            self.register_buffer("output_perm", output_perm.clone().long())
        else:
            self.output_perm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.size(1) == 3 and self.ds_mean is not None and self.ds_std is not None:
            x_raw = x * self.im_std.to(device=x.device, dtype=x.dtype) + self.im_mean.to(device=x.device, dtype=x.dtype)
            x = (x_raw - self.ds_mean.to(device=x.device, dtype=x.dtype)) / self.ds_std.to(device=x.device, dtype=x.dtype)

        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]

        # TinyImageNet: convert Mammoth logit order -> RDED logit order.
        if self.output_perm is not None and out.dim() == 2 and out.size(1) == self.output_perm.numel():
            out = out[:, self.output_perm.to(device=out.device)]

        return out

class ErRDED(Er):
    NAME = "er_rded"

    def _stage2_slca_classifier_alignment(self, device: torch.device) -> None:
        if self._slca_class_means is None or self._slca_class_vars is None:
            return

        seen_classes = int(self.n_seen_classes)
        if seen_classes <= 0:
            return

        ca_epochs = int(self._slca_ca_epochs)
        if ca_epochs <= 0:
            return

        num_sampled = int(self._slca_num_sampled_pcls)
        ca_lr = float(self._slca_ca_lr)

        if self._rded_debug:
            print(
                "[SLCA-CA START]",
                f"seen_classes={seen_classes}",
                f"num_sampled={num_sampled}",
                f"ca_epochs={ca_epochs}",
                f"ca_lr={ca_lr}",
                flush=True,
            )

        net = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net

        old_requires_grad = {}
        for name, p in net.named_parameters():
            old_requires_grad[name] = p.requires_grad
            p.requires_grad_(False)

        head_module = None
        if hasattr(net, "head"):
            head_module = net.head
        elif hasattr(net, "classifier"):
            head_module = net.classifier
        elif hasattr(net, "fc"):
            head_module = net.fc

        if head_module is None:
            raise RuntimeError("Cannot find head module for SLCA CA.")

        for p in head_module.parameters():
            p.requires_grad_(True)

        opt = torch.optim.SGD(
            [p for p in head_module.parameters() if p.requires_grad],
            lr=ca_lr,
            momentum=0.9,
            weight_decay=float(getattr(self.args, "optim_wd", 0.0)),
        )

        was_training = self.net.training
        self.net.eval()
        head_module.train()

        means = self._slca_class_means[:seen_classes].to(device)
        vars_ = self._slca_class_vars[:seen_classes].to(device).clamp_min(1e-4)

        for _ in range(ca_epochs):
            sampled_feats = []
            sampled_labels = []

            for c in range(seen_classes):
                eps = torch.randn(num_sampled, means.size(1), device=device)
                feats = means[c].unsqueeze(0) + eps * torch.sqrt(vars_[c]).unsqueeze(0)
                sampled_feats.append(feats)
                sampled_labels.append(
                    torch.full((num_sampled,), c, dtype=torch.long, device=device)
                )

            sampled_feats = torch.cat(sampled_feats, dim=0)
            sampled_labels = torch.cat(sampled_labels, dim=0)

            perm = torch.randperm(sampled_feats.size(0), device=device)
            sampled_feats = sampled_feats[perm]
            sampled_labels = sampled_labels[perm]

            bs = 256
            for st in range(0, sampled_feats.size(0), bs):
                feat_b = sampled_feats[st:st + bs]
                label_b = sampled_labels[st:st + bs]

                logits = self._slca_head_forward(feat_b)
                loss = F.cross_entropy(logits[:, :seen_classes], label_b)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        for name, p in net.named_parameters():
            if name in old_requires_grad:
                p.requires_grad_(old_requires_grad[name])

        self.net.train(was_training)

        if self._rded_debug:
            print("[SLCA-CA] finished", f"seen_classes={seen_classes}", flush=True)

    def _slca_head_forward(self, feats: torch.Tensor) -> torch.Tensor:
        net = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net
        if hasattr(net, "head"):
            return net.head(feats)
        if hasattr(net, "classifier"):
            return net.classifier(feats)
        if hasattr(net, "fc"):
            return net.fc(feats)
        raise RuntimeError("Cannot find classifier head for SLCA CA.")

    def _compute_slca_stats_current_task(self, dataset, device: torch.device) -> None:
        raw_ds = self._extract_indexable_train_ds(dataset)
        ds = self._XYDataset(raw_ds)

        try:
            if hasattr(self.dataset, "get_offsets"):
                start_c, end_c = self.dataset.get_offsets(getattr(self, "current_task", None))
                max_local = end_c - start_c - 1
                seen_local = self._seen_classes(ds, device)
                if seen_local and max(seen_local) <= max_local:
                    ds = self._LabelOffsetDataset(ds, offset=start_c)
        except Exception:
            pass

        current_classes = self._seen_classes(ds, device)
        if not current_classes:
            return

        total_classes = int(getattr(self.dataset, "N_CLASSES", 0) or self.n_seen_classes)
        if total_classes <= 0:
            total_classes = int(self.n_seen_classes)

        was_training = self.net.training
        self.net.eval()
        feats_by_class = {int(c): [] for c in current_classes}
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.long().to(device)
                xb = apply_transform(xb, transform=self.transform)
                feats = self._extract_features_for_slca(xb).detach().float().cpu()
                for f, y in zip(feats, yb.detach().cpu()):
                    c = int(y.item())
                    if c in feats_by_class:
                        feats_by_class[c].append(f)

        self.net.train(was_training)

        first_feats = None
        for xs in feats_by_class.values():
            if xs:
                first_feats = torch.stack(xs, dim=0)
                break
        if first_feats is None:
            return

        feat_dim = int(first_feats.size(1))
        self._slca_feature_dim = feat_dim

        if self._slca_class_means is None:
            self._slca_class_means = torch.zeros(total_classes, feat_dim, dtype=torch.float32)
            self._slca_class_vars = torch.ones(total_classes, feat_dim, dtype=torch.float32) * 1e-4
        elif self._slca_class_means.size(0) < total_classes:
            old_c = self._slca_class_means.size(0)
            new_means = torch.zeros(total_classes, feat_dim, dtype=torch.float32)
            new_vars = torch.ones(total_classes, feat_dim, dtype=torch.float32) * 1e-4
            new_means[:old_c] = self._slca_class_means
            new_vars[:old_c] = self._slca_class_vars
            self._slca_class_means = new_means
            self._slca_class_vars = new_vars

        for c, xs in feats_by_class.items():
            if not xs:
                continue
            x = torch.stack(xs, dim=0).float()
            self._slca_class_means[c] = x.mean(dim=0)
            if x.size(0) > 1:
                self._slca_class_vars[c] = x.var(dim=0, unbiased=True).clamp_min(1e-4)
            else:
                self._slca_class_vars[c] = torch.ones(feat_dim) * 1e-4

        if self._rded_debug:
            print(
                "[SLCA-STATS]",
                f"classes={current_classes[:3]}...{current_classes[-3:]}",
                f"feat_dim={feat_dim}",
                flush=True,
            )

    def _extract_features_for_slca(self, inputs: torch.Tensor) -> torch.Tensor:
        net = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net
        try:
            feats = net(inputs, returnt="features")
        except TypeError:
            if hasattr(net, "features"):
                feats = net.features(inputs)
            elif hasattr(net, "forward_features"):
                feats = net.forward_features(inputs)
            else:
                raise RuntimeError("Cannot extract features for SLCA from this backbone.")
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        if feats.dim() == 3:
            feats = feats[:, 0]
        return feats

    @staticmethod
    def get_parser(parser):
        parser = Er.get_parser(parser)
        g = parser.add_argument_group("RDED")
        g.add_argument("--rded_paper_loss_weight", type=float, default=0.0)
        g.add_argument("--rded_paper_loss_temp", type=float, default=2.0)
        
        g.add_argument("--rded_use_slca_ca", type=int, default=0)
        g.add_argument("--rded_slca_ca_epochs", type=int, default=5)
        g.add_argument("--rded_slca_num_sampled_pcls", type=int, default=256)
        g.add_argument("--rded_slca_ca_lr", type=float, default=None)
        g.add_argument("--rded_use_slow_learner", type=int, default=0)
        g.add_argument("--rded_backbone_lr", type=float, default=1e-4)
        g.add_argument("--rded_head_lr", type=float, default=None)
        g.add_argument("--rded_adaptive_quota", type=int, default=0)
        g.add_argument("--rded_protected_budget", type=int, default=0)
        g.add_argument(
            "--rded_store_raw_selected",
            type=int,
            default=0,
            help="If 1, use RDED crop scoring to select samples, but store the original raw images.",
        )
        g.add_argument("--rded_gather_limit", type=int, default=None)
        g.add_argument("--rded_root", type=str, required=True)
        g.add_argument("--rded_bridge_rel", type=str, default="scripts/rded_bridge.py")
        g.add_argument("--rded_per_class", type=int, default=10)
        g.add_argument("--rded_iters", type=int, default=500)
        g.add_argument("--rded_lr", type=float, default=0.1)
        g.add_argument("--rded_augment", type=int, default=1)
        g.add_argument("--rded_seed", type=int, default=1)
        g.add_argument("--rded_gather_bs", type=int, default=256)
        g.add_argument("--rded_gather_workers", type=int, default=0)
        g.add_argument("--rded_factor", type=int, default=2, help="RDED mix grid factor (affects distillation + replay aug).")
        g.add_argument("--rded_num_crop", type=int, default=5, help="RDED multi-crop count during distillation.")
        g.add_argument("--rded_mipc", type=int, default=600, help="RDED candidates-per-class (mipc) during distillation.")
        g.add_argument("--rded_input_size", type=int, default=32, help="Input size used by RDED (e.g., 32 for CIFAR).")
        g.add_argument("--rded_max_scale_crops", type=float, default=1.0, help="Max scale for RDED replay RandomResizedCrop.")
        g.add_argument("--rded_arch_name", type=str, default=None, help="(Legacy) Teacher arch for RDED distillation (e.g., resnet18_modified).")
        g.add_argument("--teacher_ckpt", type=str, default=None)
        g.add_argument("--rded_identity", action="store_true")
        g.add_argument("--rded_debug", action="store_true")
        g.add_argument("--kd_replay", type=int, default=0, help="Enable RDED-style reconstructed label KD during replay.")
        g.add_argument("--kd_on_replay_only", type=int, default=1, help="Apply KD only on replay samples (1) or all (0).")
        g.add_argument("--kd_temperature", type=float, default=20.0, help="Temperature for KD softmax/log-softmax.")
        g.add_argument("--kd_mix_type", type=str, default="cutmix", choices=["mixup", "cutmix", "none"])
        g.add_argument("--kd_mixup", type=float, default=0.8, help="Mixup alpha.")
        g.add_argument("--kd_cutmix", type=float, default=1.0, help="Cutmix alpha.")
        g.add_argument("--kd_loss_weight", type=float, default=1.0, help="Weight for KD loss when combining with CE.")
        g.add_argument("--kd_shuffle_patches", type=int, default=0, help="If >0, apply ShufflePatches with this factor before mix_aug.")
        g.add_argument("--rded_store_raw_replay", type=int, default=0, help="If 1, also store raw stream samples in the (unprotected) buffer.")
        g.add_argument("--rded_replay_steps", type=int, default=1, help="Number of KD minibatches on protected (distilled) replay per observe() step.")
        g.add_argument("--rded_replay_bs", type=int, default=0, help="Batch size for KD replay; 0 uses minibatch_size.")
        g.add_argument("--rded_teacher_arch", type=str, default=None, help="Teacher arch to use for KD if --teacher_ckpt is not provided (e.g., resnet18_modified).")
        g.add_argument("--rded_teacher_dataset", type=str, default="cifar100", help="Dataset key for teacher loader (e.g., cifar100, cifar10, tinyimagenet).")
        g.add_argument("--rded_tinyimg_map_k", type=int, default=32, help="TinyImageNet: samples/class to infer current->RDED label mapping from teacher.")
        g.add_argument(
            "--rded_buffer_augment",
            type=str,
            default="ricap_patchmix",
            choices=["none", "patchmix", "ricap", "ricap_patchmix", "soft_cutmix"],
        )
        g.add_argument("--rded_replay_ce_weight", type=float, default=0.8)
        g.add_argument("--rded_der_weight", type=float, default=0.3)
        g.add_argument("--rded_ricap_beta", type=float, default=0.3)
        g.add_argument("--rded_patchmix_beta", type=float, default=0.5)
        g.add_argument("--rded_patchmix_grid", type=int, default=2)
        g.add_argument("--rded_patchmix_prob", type=float, default=0.5)
        g.add_argument("--rded_proto_age_prior", type=float, default=0.0)
        g.add_argument("--rded_use_prototypes", type=int, default=0)
        g.add_argument("--rded_proto_weight", type=float, default=0.3)
        g.add_argument("--rded_use_task_gate", type=int, default=0)
        g.add_argument("--rded_task_gate_scale", type=float, default=20.0)
        g.add_argument("--rded_task_gate_weight", type=float, default=0.35)
        g.add_argument("--rded_task_age_prior", type=float, default=0.0)
        g.add_argument("--rded_task_age_growth", type=float, default=0.5)
        g.add_argument("--rded_task_age_max", type=float, default=3.0)
        g.add_argument("--rded_task_bias_reg", type=float, default=0.01)
        g.add_argument("--rded_task_bias_aug_repeats", type=int, default=6)
        g.add_argument("--rded_class_bias_reg", type=float, default=0.02)
        g.add_argument("--rded_class_bias_steps", type=int, default=0)
        g.add_argument("--rded_balance_steps", type=int, default=0)
        g.add_argument("--rded_balance_lr_scale", type=float, default=0.1)
        g.add_argument("--rded_xder_gamma", type=float, default=0.85)
        g.add_argument("--rded_future_constraint", type=int, default=1)
        g.add_argument("--rded_past_constraint", type=int, default=0)
        g.add_argument("--rded_constr_eta", type=float, default=0.1)
        g.add_argument("--rded_constr_margin", type=float, default=0.3)
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super().__init__(backbone, loss, args, transform, dataset=dataset)
        assert isinstance(self.buffer, Buffer)

        if not isinstance(self.net, _RDEDLogitBiasWrapper):
            self.net = _RDEDLogitBiasWrapper(self.net).to(getattr(self, "device", "cpu"))

        if not isinstance(self.buffer, ProtectedBuffer):
            strategy = getattr(self.args, "sample_selection_strategy", "reservoir")
            extra = {}
            if strategy == "abs":
                ds = getattr(self, "dataset", None)
                if ds is None:
                    raise ValueError("ABS sampling requires a dataset to be provided.")
                extra["dataset"] = ds
            self.buffer = ProtectedBuffer(
                self.args.buffer_size,
                device=getattr(self, "device", "cpu"),
                sample_selection_strategy=strategy,
                **extra,
            )

        self._paper_loss_weight = float(getattr(args, "rded_paper_loss_weight", 0.0))
        self._paper_loss_temp = float(getattr(args, "rded_paper_loss_temp", 2.0))
        
        self._rded_adaptive_quota = bool(int(getattr(args, "rded_adaptive_quota", 0)))
        self._rded_protected_budget = int(getattr(args, "rded_protected_budget", 0))
        self._rded_store_raw_selected = bool(int(getattr(args, "rded_store_raw_selected", 0)))

        self._rded_per_class = int(args.rded_per_class)
        self._rded_identity = bool(getattr(args, "rded_identity", False))
        self._rded_debug = bool(getattr(args, "rded_debug", False))
        self._kd_enabled = bool(int(getattr(args, "kd_replay", 0)))
        self._kd_on_replay_only = bool(getattr(args, "kd_on_replay_only", True))
        self._kd_temperature = float(getattr(args, "kd_temperature", 20.0))
        self._kd_mix_cfg = Namespace(
            mix_type=(args.kd_mix_type if args.kd_mix_type != "none" else None),
            mixup=float(getattr(args, "kd_mixup", 0.0)),
            cutmix=float(getattr(args, "kd_cutmix", 0.0)),
        )
        self._kd_shuffle = ShufflePatches(int(args.kd_shuffle_patches)) if int(getattr(args, "kd_shuffle_patches", 0)) > 0 else None
        self._kd_loss_weight = float(getattr(args, "kd_loss_weight", 1.0))
        self._kd_criterion = nn.KLDivLoss(reduction="batchmean")
        self._teacher_model: Optional[nn.Module] = None
        self._store_raw_replay = bool(int(getattr(args, "rded_store_raw_replay", 0)))
        self._rded_replay_steps = int(getattr(args, "rded_replay_steps", 1))
        self._rded_replay_bs = int(getattr(args, "rded_replay_bs", 0)) or int(getattr(args, "minibatch_size", 0) or 0)
        self._teacher_arch = getattr(args, "rded_teacher_arch", None)
        self._teacher_dataset = str(getattr(args, "rded_teacher_dataset", "cifar100"))
        self._rded_factor = int(getattr(args, "rded_factor", 2))
        self._rded_input_size = int(getattr(args, "rded_input_size", 32))
        self._rded_max_scale_crops = float(getattr(args, "rded_max_scale_crops", 1.0))
        self._tinyimg_cur_to_rded: Optional[torch.Tensor] = None
        self._tinyimg_rded_to_cur: Optional[torch.Tensor] = None
        self._tinyimg_map_k = int(getattr(args, "rded_tinyimg_map_k", 32))
        self._buffer_augment = str(getattr(args, "rded_buffer_augment", "ricap_patchmix"))
        self._replay_ce_weight = float(getattr(args, "rded_replay_ce_weight", 2.0))
        self._der_weight = float(getattr(args, "rded_der_weight", 1.0))
        self._ricap_beta = float(getattr(args, "rded_ricap_beta", 0.3))
        self._patchmix_beta = float(getattr(args, "rded_patchmix_beta", 0.5))
        self._patchmix_grid = max(1, int(getattr(args, "rded_patchmix_grid", 2)))
        self._patchmix_prob = min(1.0, max(0.0, float(getattr(args, "rded_patchmix_prob", 0.5))))
        self._prototype_labels: Optional[torch.Tensor] = None
        self._prototype_features: Optional[torch.Tensor] = None
        self._prototype_bias: Optional[torch.Tensor] = None
        self._prototype_scale = 20.0
        self._prototype_age_prior = float(getattr(args, "rded_proto_age_prior", 0.0))
        self._use_prototypes = bool(int(getattr(args, "rded_use_prototypes", 0)))
        self._prototype_weight = float(getattr(args, "rded_proto_weight", 0.3))
        self._task_proto_ids: Optional[torch.Tensor] = None
        self._task_proto_features: Optional[torch.Tensor] = None
        self._task_proto_bias: Optional[torch.Tensor] = None
        self._use_task_gate = bool(int(getattr(args, "rded_use_task_gate", 0)))
        self._task_gate_scale = float(getattr(args, "rded_task_gate_scale", 20.0))
        self._task_gate_weight = float(getattr(args, "rded_task_gate_weight", 0.35))
        self._task_age_prior = float(getattr(args, "rded_task_age_prior", 1.2))
        self._task_age_growth = float(getattr(args, "rded_task_age_growth", 0.5))
        self._task_age_max = float(getattr(args, "rded_task_age_max", 3.0))
        self._task_bias_reg = float(getattr(args, "rded_task_bias_reg", 0.01))
        self._task_bias_aug_repeats = max(1, int(getattr(args, "rded_task_bias_aug_repeats", 6)))
        self._class_bias_reg = float(getattr(args, "rded_class_bias_reg", 0.02))
        self._class_bias_steps = int(getattr(args, "rded_class_bias_steps", 0))
        self._balance_steps = int(getattr(args, "rded_balance_steps", 120))
        self._balance_lr_scale = float(getattr(args, "rded_balance_lr_scale", 0.1))
        self._xder_gamma = float(getattr(args, "rded_xder_gamma", 0.85))
        self._future_constraint = bool(int(getattr(args, "rded_future_constraint", 1)))
        self._past_constraint = bool(int(getattr(args, "rded_past_constraint", 0)))
        self._constr_eta = float(getattr(args, "rded_constr_eta", 0.1))
        self._constr_margin = float(getattr(args, "rded_constr_margin", 0.3))
        self.update_counter = torch.zeros(int(getattr(self.args, "buffer_size", 0) or 0), device=self.buffer.device)
        
        if getattr(self.dataset, "NAME", "").startswith("seq-tinyimg"):
            n_classes = int(getattr(self.dataset, "N_CLASSES", 200) or 200)
            self._tinyimg_cur_to_rded = torch.full((n_classes,), -1, dtype=torch.long)
            self._tinyimg_rded_to_cur = torch.full((200,), -1, dtype=torch.long)
            if self._teacher_dataset == "cifar100":
                self._teacher_dataset = "tinyimagenet"
                args.rded_teacher_dataset = "tinyimagenet"
            if self._teacher_arch is None:
                self._teacher_arch = "resnet18_modified"
                args.rded_teacher_arch = "resnet18_modified"
            if self._rded_input_size == 32:
                self._rded_input_size = 64
                args.rded_input_size = 64
        self._rded_replay_transform = self._build_rded_replay_transform()

        self._slca_class_means = None
        self._slca_class_vars = None
        self._slca_feature_dim = None
        self._slca_ca_epochs = int(getattr(args, "rded_slca_ca_epochs", 5))
        self._slca_num_sampled_pcls = int(getattr(args, "rded_slca_num_sampled_pcls", 256))
        ca_lr = getattr(args, "rded_slca_ca_lr", None)
        if ca_lr is None:
            ca_lr = getattr(args, "lr", 0.001)
        self._slca_ca_lr = float(ca_lr)

        self._rded_input_bridge: Optional[_DatasetNormToImageNetNorm] = None
        self._rded_src_mean = None
        self._rded_src_std = None
        self._rded_src_mean = None
        self._rded_src_std = None
        self._rded_input_bridge = None


        cfg: Dict[str, Any] = dict(
            iters=int(args.rded_iters),
            lr=float(args.rded_lr),
            augment=bool(args.rded_augment),
            seed=int(args.rded_seed),
            gather_bs=int(args.rded_gather_bs),
            gather_workers=int(args.rded_gather_workers),
            factor=int(getattr(args, "rded_factor", 2)),
            num_crop=int(getattr(args, "rded_num_crop", 5)),
            mipc=int(getattr(args, "rded_mipc", 600)),
            input_size=int(getattr(args, "rded_input_size", 32)),
            identity=bool(getattr(args, "rded_identity", False)),
            debug=bool(getattr(args, "rded_debug", False)),
            dataset_name=str(getattr(args, "rded_teacher_dataset", "cifar100")),
            return_raw_selected=bool(getattr(args, "rded_store_raw_selected", 0)),
        )
        distill_teacher_arch = getattr(args, "rded_arch_name", None) or getattr(args, "rded_teacher_arch", None)
        if distill_teacher_arch:
            cfg["teacher_arch"] = str(distill_teacher_arch)
        teacher_ckpt = getattr(args, "teacher_ckpt", None)
        if teacher_ckpt:
            cfg["teacher_ckpt"] = teacher_ckpt
        if getattr(args, "rded_gather_limit", None) is not None:
            cfg["gather_limit"] = int(args.rded_gather_limit)

        self._rded = RDEDDistiller(
            cfg=cfg,
            rded_root=args.rded_root,
            main_py_rel=args.rded_bridge_rel,
            backend=None,
        )

        if int(getattr(args, "rded_use_slow_learner", 0)):
            self._reset_optimizer_for_slow_learner()

    class _XYDataset(Dataset):
        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            item = self.base[idx]

            if isinstance(item, (tuple, list)):
                if len(item) >= 3:
                    return item[2], item[1]
                return item[0], item[1]

            if isinstance(item, dict):
                x = (item.get("not_aug_input") or item.get("not_aug_x") or item.get("not_aug_image") or
                    item.get("input") or item.get("data") or item.get("x") or item.get("image"))
                y = (item.get("target") or item.get("label") or item.get("y") or
                    item.get("targets") or item.get("labels"))
                return x, y

            raise TypeError(type(item))

    class _LabelMapDataset(Dataset):
        """
        Lightweight wrapper to remap integer labels on the fly.
        """
        def __init__(self, base: Dataset, label_map: torch.Tensor):
            self.base = base
            self.label_map = label_map.clone().long()

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            x, y = self.base[idx]
            if torch.is_tensor(y):
                yi = int(y.item())
            else:
                yi = int(y)
            if 0 <= yi < self.label_map.numel():
                mapped = int(self.label_map[yi].item())
                if mapped < 0:
                    raise RuntimeError(f"TinyImageNet label {yi} has no RDED mapping.")
                y = mapped
            return x, y

    class _LabelOffsetDataset(Dataset):
        """
        Adds a constant offset to integer labels (task-local -> global).
        """
        def __init__(self, base: Dataset, offset: int):
            self.base = base
            self.offset = int(offset)

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            x, y = self.base[idx]
            if torch.is_tensor(y):
                y = y.long() + self.offset
            else:
                y = int(y) + self.offset
            return x, y

    def _ensure_tinyimg_mapping(self, dataset: Dataset, device: torch.device, target_labels: List[int]) -> None:
        """
        Fill current-label -> RDED-label mapping for TinyImageNet.

        Mammoth TinyImageNet class ids and RDED TinyImageNet class ids may not use
        the same ordering. This function uses the static mapping table already
        defined at the top of the file:
            _TINYIMG_MAMMOTH_TO_RDED
            _TINYIMG_RDED_TO_MAMMOTH
        """
        if self._tinyimg_cur_to_rded is None or self._tinyimg_rded_to_cur is None:
            return

        target_labels = [int(c) for c in target_labels]
        if not target_labels:
            return

        n_cur = int(self._tinyimg_cur_to_rded.numel())
        n_rded = int(self._tinyimg_rded_to_cur.numel())

        for c in target_labels:
            if c < 0 or c >= n_cur:
                continue

            rded_id = int(_TINYIMG_MAMMOTH_TO_RDED[c])

            if rded_id < 0 or rded_id >= n_rded:
                raise RuntimeError(
                    f"TinyImageNet mapping invalid: current label {c} maps to RDED label {rded_id}."
                )

            self._tinyimg_cur_to_rded[c] = int(rded_id)
            self._tinyimg_rded_to_cur[rded_id] = int(c)

        if getattr(self, "_rded_debug", False):
            mapped = int((self._tinyimg_cur_to_rded >= 0).sum().item())
            print(
                "[TINY MAP DEBUG]",
                f"mapped_n={mapped}",
                f"target_minmax={(min(target_labels), max(target_labels)) if target_labels else None}",
                flush=True,
            )

    def _extract_indexable_train_ds(self, dataset) -> Dataset:
        if hasattr(dataset, "train_loader") and dataset.train_loader is not None:
            tl = dataset.train_loader
            if isinstance(tl, (list, tuple)):
                task_idx = getattr(self, "current_task", 0)
                task_idx = max(0, min(task_idx, len(tl) - 1))
                tl = tl[task_idx]
            cand = getattr(tl, "dataset", None)
            if cand is not None and hasattr(cand, "__len__"):
                return cand

        cand = getattr(dataset, "train_dataset", None)
        if cand is not None:
            base = getattr(cand, "dataset", cand)
            if hasattr(base, "__len__"):
                return base

        raise RuntimeError("Could not extract an indexable train dataset.")

    def _seen_classes(self, dataset, device):
        loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
        ys = []
        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) >= 2:
                        y = batch[1]
                    else:
                        continue
                elif isinstance(batch, dict):
                    y = batch.get("targets") or batch.get("labels") or batch.get("y")
                else:
                    continue
                if y is None:
                    continue
                if not torch.is_tensor(y):
                    try:
                        y = torch.as_tensor(y)
                    except Exception:
                        continue
                ys.append(y.to(device))
                if sum(t.numel() for t in ys) >= 50000:
                    break
        if not ys:
            return []
        y_all = torch.cat(ys)
        return sorted(torch.unique(y_all).tolist())

    def _get_device(self) -> torch.device:
        if hasattr(self, "device"):
            return torch.device(self.device)
        return next(self.net.parameters()).device

    @staticmethod
    def _is_imagenet_stats(mean, std) -> bool:
        try:
            m = tuple(float(x) for x in mean)
            s = tuple(float(x) for x in std)
        except Exception:
            return False
        if len(m) != 3 or len(s) != 3:
            return False
        return all(abs(a - b) < 1e-6 for a, b in zip(m, _IMAGENET_MEAN)) and all(abs(a - b) < 1e-6 for a, b in zip(s, _IMAGENET_STD))

    def _infer_dataset_norm_stats(self):
        ds = getattr(self, "dataset", None)
        if ds is None:
            return None, None
        mean = getattr(ds, "MEAN", None)
        std = getattr(ds, "STD", None)
        if mean is not None and std is not None:
            return mean, std
        try:
            norm = ds.get_normalization_transform()
            mean = getattr(norm, "mean", None)
            std = getattr(norm, "std", None)
            if mean is not None and std is not None:
                return mean, std
        except Exception:
            pass
        return None, None

    def _build_rded_replay_transform(self) -> tv_transforms.Compose:
        factor = max(1, int(self._rded_factor))
        scale_min = 1.0 / float(factor)
        scale_max = float(self._rded_max_scale_crops)
        if scale_max < scale_min:
            scale_max = scale_min

        augment = [
            ShufflePatches(factor),
            tv_transforms.RandomResizedCrop(
                size=self._rded_input_size,
                scale=(scale_min, scale_max),
                antialias=True,
            ),
            tv_transforms.RandomHorizontalFlip(),
        ]

        mean, std = self._infer_dataset_norm_stats()
        if mean is not None and std is not None:
            augment.append(tv_transforms.Normalize(mean, std))

        return tv_transforms.Compose(augment)

    def begin_task(self, dataset):
        if getattr(self, "_rded_debug", False):
            print(f"[DBG] ErRDED.begin_task called: current_task={getattr(self, 'current_task', None)}")

        try:
            super().begin_task(dataset)
        except Exception:
            pass

        if self._tinyimg_cur_to_rded is None:
            return

        device = self._get_device()

        try:
            raw_ds = self._extract_indexable_train_ds(dataset)
        except Exception:
            raw_ds = getattr(dataset, "train_dataset", None) or dataset

        ds = self._XYDataset(raw_ds)

        try:
            if hasattr(self.dataset, "get_offsets"):
                start_c, end_c = self.dataset.get_offsets(getattr(self, "current_task", None))
                max_local = end_c - start_c - 1
                seen_local = self._seen_classes(ds, device)
                if seen_local and max(seen_local) <= max_local:
                    ds = self._LabelOffsetDataset(ds, offset=start_c)
        except Exception:
            pass

        cur_labels = self._seen_classes(ds, device)
        self._ensure_tinyimg_mapping(ds, device, cur_labels)

        if getattr(self, "_rded_debug", False):
            cur_to_rded = self._tinyimg_cur_to_rded
            print(f"[DBG BEGIN_TASK_MAP] mapped_n={int((cur_to_rded>=0).sum())} "
                f"cur_labels_minmax={(min(cur_labels), max(cur_labels)) if cur_labels else None}")

    def _forward_unbiased(self, inputs: torch.Tensor) -> torch.Tensor:
        if isinstance(self.net, _RDEDLogitBiasWrapper):
            return self.net.forward_unbiased(inputs)
        return self.net(inputs)

    def _features(self, inputs: torch.Tensor) -> torch.Tensor:
        net = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net
        if hasattr(net, "features"):
            return net.features(inputs)
        try:
            return net(inputs, returnt="features")
        except TypeError:
            return net(inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._use_task_gate
            and not self.net.training
            and self._task_proto_features is not None
            and self._task_proto_ids is not None
            and self._task_proto_features.numel() > 0
        ):
            dataset = getattr(self, "dataset", None)
            classes_per_task = int(getattr(dataset, "N_CLASSES_PER_TASK", 0) or 0)
            if classes_per_task > 0:
                base_logits = self.net(x)
                feats = F.normalize(self._features(x), dim=1)
                task_feats = self._task_proto_features.to(device=x.device, dtype=feats.dtype)
                task_ids = self._task_proto_ids.to(device=x.device)
                task_logits = self._task_gate_scale * feats.matmul(task_feats.t())
                if self._task_proto_bias is not None and self._task_proto_bias.numel() == task_logits.size(1):
                    task_logits = task_logits + self._task_proto_bias.to(device=x.device, dtype=task_logits.dtype)
                out = base_logits.clone()
                num_classes = base_logits.size(1)
                centered = task_logits - task_logits.mean(dim=1, keepdim=True)
                for col, task_id in enumerate(task_ids.tolist()):
                    task_id = int(task_id)
                    start = task_id * classes_per_task
                    end = min(start + classes_per_task, num_classes)
                    if start < end:
                        out[:, start:end] = out[:, start:end] + self._task_gate_weight * centered[:, col].view(-1, 1)
                return out

        if (
            self._use_prototypes
            and
            not self.net.training
            and self._prototype_features is not None
            and self._prototype_labels is not None
            and self._prototype_features.numel() > 0
        ):
            feats = F.normalize(self._features(x), dim=1)
            protos = self._prototype_features.to(device=x.device, dtype=feats.dtype)
            labels = self._prototype_labels.to(device=x.device)
            proto_logits = self._prototype_scale * feats.matmul(protos.t())
            if self._prototype_bias is not None and self._prototype_bias.numel() == proto_logits.size(1):
                proto_logits = proto_logits + self._prototype_bias.to(device=x.device, dtype=proto_logits.dtype)
            dataset = getattr(self, "dataset", None)
            classes_per_task = int(getattr(dataset, "N_CLASSES_PER_TASK", 0) or 0)
            if classes_per_task > 0 and self._prototype_age_prior != 0:
                max_task = max(0, int(getattr(self, "current_task", 0)) - 1)
                task_ids = torch.div(labels, classes_per_task, rounding_mode="floor")
                proto_logits = proto_logits + self._prototype_age_prior * (max_task - task_ids).clamp(min=0).to(proto_logits.dtype)
            base_logits = self.net(x)
            out = base_logits.clone()
            out[:, labels] = out[:, labels] + self._prototype_weight * proto_logits
            return out
        return self.net(x)

    def _buffer_items_by_class(self) -> Dict[int, List[torch.Tensor]]:
        out: Dict[int, List[torch.Tensor]] = {}
        if self.buffer.is_empty() or not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "labels"):
            return out
        examples = self.buffer.examples[:len(self.buffer)].detach().cpu()
        labels = self.buffer.labels[:len(self.buffer)].detach().long().cpu()
        for x, y in zip(examples, labels):
            out.setdefault(int(y.item()), []).append(x)
        return out

    def _current_task_items_by_class(self, dataset: Dataset, classes: List[int], quota: int) -> Dict[int, List[torch.Tensor]]:
        wanted = {int(c): [] for c in classes}
        if not wanted or quota <= 0:
            return wanted
        loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)
        with torch.no_grad():
            for xb, yb in loader:
                if not torch.is_tensor(yb):
                    yb = torch.as_tensor(yb)
                for xi, yi in zip(xb, yb):
                    ci = int(yi.item())
                    bucket = wanted.get(ci)
                    if bucket is None or len(bucket) >= quota:
                        continue
                    bucket.append(xi.detach().cpu())
                if all(len(v) >= quota for v in wanted.values()):
                    break
        return wanted

    @staticmethod
    def _take_balanced(items_by_class: Dict[int, List[torch.Tensor]], buffer_size: int):
        classes = sorted(c for c, xs in items_by_class.items() if xs)
        if not classes:
            return None
        quota = max(1, buffer_size // len(classes))
        selected_x, selected_y, leftovers = [], [], []
        for c in classes:
            xs = items_by_class[c]
            order = torch.randperm(len(xs)).tolist()
            take = min(quota, len(xs))
            for pos in order[:take]:
                selected_x.append(xs[pos])
                selected_y.append(c)
            for pos in order[take:]:
                leftovers.append((c, xs[pos]))
        remaining = buffer_size - len(selected_x)
        if remaining > 0 and leftovers:
            for pos in torch.randperm(len(leftovers)).tolist()[:remaining]:
                c, x = leftovers[pos]
                selected_x.append(x)
                selected_y.append(c)
        if not selected_x:
            return None
        
        perm = torch.randperm(len(selected_x)).tolist()
        xs = torch.stack([selected_x[i] for i in perm], dim=0)
        ys = torch.tensor([selected_y[i] for i in perm], dtype=torch.long)
        return xs, ys

    def _rebuild_balanced_buffer(self, dataset: Dataset, device: torch.device) -> None:
        current_classes = [int(c) for c in self._seen_classes(dataset, device)]
        items = self._buffer_items_by_class()
        seen_classes = sorted(set(items.keys()).union(current_classes))
        if not seen_classes:
            return
        quota = max(1, int(self.buffer.buffer_size) // len(seen_classes))
        for c, xs in self._current_task_items_by_class(dataset, current_classes, quota).items():
            if xs:
                items[c] = xs
        packed = self._take_balanced(items, int(self.buffer.buffer_size))
        if packed is None:
            return
        xs, ys = packed
        with torch.no_grad():
            logit_inputs = apply_transform(xs.to(device), transform=self.transform)
            logits = self._forward_unbiased(logit_inputs).detach().cpu()
        self.buffer.empty()
        if hasattr(self.buffer, "set_protected_size"):
            self.buffer.set_protected_size(0)
        self.buffer.add_data(
            examples=xs.to(self.buffer.device),
            labels=ys.to(self.buffer.device),
            logits=logits.to(self.buffer.device),
        )

    def _buffer_all_batch(self, device: torch.device):
        if self.buffer.is_empty() or not hasattr(self.buffer, "get_all_data"):
            return None
        batch = self.buffer.get_all_data(transform=self.transform, device=device)
        if len(batch) < 2:
            return None
        return batch[0], batch[1].long()

    def _refresh_buffer_logits(self, device: torch.device) -> None:
        if self.buffer.is_empty() or not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "logits"):
            return
        examples = self.buffer.examples[:len(self.buffer)].detach()
        was_training = self.net.training
        self.net.eval()
        refreshed = []
        with torch.no_grad():
            for start in range(0, examples.size(0), 128):
                xb = examples[start:start + 128].to(device)
                xb = apply_transform(xb, transform=self.transform)
                refreshed.append(self._forward_unbiased(xb).detach().to(self.buffer.device))
        self.net.train(was_training)
        if refreshed:
            self.buffer.logits[:len(self.buffer)] = torch.cat(refreshed, dim=0)

    def _calibrate_logit_bias_from_buffer(self, device: torch.device) -> None:
        if not isinstance(self.net, _RDEDLogitBiasWrapper):
            return
        if self.buffer.is_empty() or not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "labels"):
            return
        raw_inputs = self.buffer.examples[:len(self.buffer)].detach().to(device)
        labels = self.buffer.labels[:len(self.buffer)].detach().long().to(device)
        if raw_inputs.numel() == 0 or labels.numel() == 0:
            return
        was_training = self.net.training
        self.net.eval()
        logit_sum = None
        with torch.no_grad():
            for _ in range(int(self._task_bias_aug_repeats)):
                aug_inputs = apply_transform(raw_inputs, transform=self.transform)
                aug_logits = self._forward_unbiased(aug_inputs).detach().float()
                logit_sum = aug_logits if logit_sum is None else logit_sum + aug_logits
            logits = logit_sum / float(self._task_bias_aug_repeats)
        self.net.train(was_training)
        if logits.dim() != 2:
            return

        num_classes = logits.size(1)
        valid = (labels >= 0) & (labels < num_classes)
        if not bool(valid.any()):
            return
        labels = labels[valid].detach().long().cpu()
        scores = logits[valid].detach().float().cpu()

        dataset = getattr(self, "dataset", None)
        classes_per_task = int(getattr(dataset, "N_CLASSES_PER_TASK", 0) or 0)
        if classes_per_task <= 0:
            n_tasks = int(getattr(dataset, "N_TASKS", 0) or 0)
            if n_tasks > 0 and num_classes % n_tasks == 0:
                classes_per_task = num_classes // n_tasks
        if classes_per_task <= 0:
            classes_per_task = 10 if num_classes % 10 == 0 else num_classes

        task_targets = torch.div(labels, classes_per_task, rounding_mode="floor")
        seen_tasks = sorted(int(t) for t in torch.unique(task_targets).tolist())
        if not seen_tasks:
            return
        task_scores = []
        for task_id in seen_tasks:
            start = task_id * classes_per_task
            end = min(start + classes_per_task, num_classes)
            task_scores.append(scores[:, start:end].max(dim=1).values)
        task_scores = torch.stack(task_scores, dim=1)
        target_map = {task_id: i for i, task_id in enumerate(seen_tasks)}
        mapped_targets = torch.tensor([target_map[int(t.item())] for t in task_targets], dtype=torch.long)

        age_strength = float(self._task_age_prior)
        if len(seen_tasks) > 4:
            age_strength += float(self._task_age_growth) * float(len(seen_tasks) - 4)
        if self._task_age_max > 0:
            age_strength = min(age_strength, float(self._task_age_max))

        prior = torch.zeros(len(seen_tasks), dtype=torch.float32)
        max_seen_task = max(seen_tasks)
        for i, task_id in enumerate(seen_tasks):
            prior[i] = age_strength * float(max_seen_task - int(task_id))
        task_bias = prior.clone().requires_grad_()
        opt = torch.optim.Adam([task_bias], lr=0.1)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            centered = task_bias - task_bias.mean()
            loss = F.cross_entropy(task_scores + centered, mapped_targets)
            loss = loss + max(float(self._task_bias_reg), 0.0) * (task_bias - prior).square().mean()
            loss.backward()
            opt.step()

        centered = task_bias.detach() - task_bias.detach().mean()
        class_prior = torch.zeros(num_classes, dtype=torch.float32)
        for i, task_id in enumerate(seen_tasks):
            start = task_id * classes_per_task
            end = min(start + classes_per_task, num_classes)
            class_prior[start:end] = centered[i]

        seen_classes = sorted(int(c) for c in torch.unique(labels).tolist() if 0 <= int(c) < num_classes)
        if not seen_classes:
            self.net.set_logit_bias(class_prior.clamp(-50.0, 50.0))
            return
        if int(self._class_bias_steps) <= 0:
            self.net.set_logit_bias(class_prior.clamp(-50.0, 50.0))
            return
        seen_idx = torch.tensor(seen_classes, dtype=torch.long)
        class_map = {c: i for i, c in enumerate(seen_classes)}
        mapped_labels = torch.tensor([class_map[int(c.item())] for c in labels], dtype=torch.long)
        prior_seen = class_prior[seen_idx].clone()
        class_bias = prior_seen.clone().requires_grad_()
        opt = torch.optim.Adam([class_bias], lr=0.05)
        steps = max(0, int(self._class_bias_steps))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            centered_class = class_bias - class_bias.mean()
            seen_scores = scores[:, seen_idx] + centered_class
            loss = F.cross_entropy(seen_scores, mapped_labels)
            loss = loss + max(float(self._class_bias_reg), 0.0) * (class_bias - prior_seen).square().mean()
            loss.backward()
            opt.step()

        full_bias = class_prior.clone()
        full_bias[seen_idx] = class_bias.detach() - class_bias.detach().mean()
        self.net.set_logit_bias(full_bias.clamp(-50.0, 50.0))

    def _refresh_buffer_prototypes(self, device: torch.device) -> None:
        batch = self._buffer_all_batch(device)
        if batch is None:
            self._prototype_labels = None
            self._prototype_features = None
            self._prototype_bias = None
            self._task_proto_ids = None
            self._task_proto_features = None
            self._task_proto_bias = None
            return
        inputs, labels = batch
        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            feats = F.normalize(self._features(inputs), dim=1)
        self.net.train(was_training)
        proto_labels, proto_feats = [], []
        for c in torch.unique(labels).tolist():
            c = int(c)
            idx = labels == c
            if not bool(idx.any()):
                continue
            proto_labels.append(c)
            proto_feats.append(F.normalize(feats[idx].mean(dim=0, keepdim=True), dim=1).squeeze(0).detach().cpu())
        if not proto_feats:
            self._prototype_labels = None
            self._prototype_features = None
            self._prototype_bias = None
            self._task_proto_ids = None
            self._task_proto_features = None
            self._task_proto_bias = None
            return
        self._prototype_labels = torch.tensor(proto_labels, dtype=torch.long)
        self._prototype_features = torch.stack(proto_feats, dim=0)
        label_to_proto = {int(c): i for i, c in enumerate(proto_labels)}
        target_idx = torch.tensor([label_to_proto[int(c.item())] for c in labels], dtype=torch.long)
        proto_logits = self._prototype_scale * feats.detach().cpu().matmul(self._prototype_features.t())
        bias = torch.zeros(len(proto_labels), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([bias], lr=0.1)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            centered = bias - bias.mean()
            loss = F.cross_entropy(proto_logits + centered, target_idx)
            loss = loss + 1e-3 * centered.square().mean()
            loss.backward()
            opt.step()
        self._prototype_bias = (bias.detach() - bias.detach().mean()).clamp(-20.0, 20.0)

        dataset = getattr(self, "dataset", None)
        classes_per_task = int(getattr(dataset, "N_CLASSES_PER_TASK", 0) or 0)
        if classes_per_task <= 0:
            self._task_proto_ids = None
            self._task_proto_features = None
            self._task_proto_bias = None
            return
        task_targets = torch.div(labels.detach().cpu(), classes_per_task, rounding_mode="floor")
        task_ids, task_feats = [], []
        feats_cpu = feats.detach().cpu()
        for task_id in torch.unique(task_targets).tolist():
            task_id = int(task_id)
            idx = task_targets == task_id
            if not bool(idx.any()):
                continue
            task_ids.append(task_id)
            task_feats.append(F.normalize(feats_cpu[idx].mean(dim=0, keepdim=True), dim=1).squeeze(0))
        if not task_feats:
            self._task_proto_ids = None
            self._task_proto_features = None
            self._task_proto_bias = None
            return
        self._task_proto_ids = torch.tensor(task_ids, dtype=torch.long)
        self._task_proto_features = torch.stack(task_feats, dim=0)
        target_map = {task_id: i for i, task_id in enumerate(task_ids)}
        mapped_targets = torch.tensor([target_map[int(t.item())] for t in task_targets], dtype=torch.long)
        task_logits = self._task_gate_scale * feats_cpu.matmul(self._task_proto_features.t())
        prior = torch.zeros(len(task_ids), dtype=torch.float32)
        max_task = max(task_ids)
        for i, task_id in enumerate(task_ids):
            prior[i] = self._task_age_prior * float(max_task - task_id)
        task_bias = prior.clone().requires_grad_()
        opt = torch.optim.Adam([task_bias], lr=0.1)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            centered = task_bias - task_bias.mean()
            loss = F.cross_entropy(task_logits + centered, mapped_targets)
            loss = loss + max(float(self._task_bias_reg), 0.0) * (task_bias - prior).square().mean()
            loss.backward()
            opt.step()
        self._task_proto_bias = (task_bias.detach() - task_bias.detach().mean()).clamp(-20.0, 20.0)

    @staticmethod
    def _soft_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    def _xder_update_logits(self, old: torch.Tensor, new: torch.Tensor, gt: torch.Tensor, task_start: int, n_tasks: int) -> torch.Tensor:
        if old.numel() == 0 or new.numel() == 0 or n_tasks <= 0:
            return old
        cpt = int(self.cpt)
        start = int(task_start) * cpt
        end = min(start + int(n_tasks) * cpt, old.size(1), new.size(1))
        if start >= end:
            return old

        updated = old.clone()
        transplant = new[:, start:end].detach().clone()
        rows = torch.arange(len(gt), device=gt.device)
        gt = gt.long()
        gt_values = old[rows, gt].detach()
        max_values = transplant.max(1).values.detach()
        mask = max_values > gt_values
        if bool(mask.any()):
            coeff = self._xder_gamma * gt_values[mask] / (max_values[mask] + 1e-8)
            transplant[mask] = transplant[mask] * coeff.unsqueeze(1)
        updated[:, start:end] = transplant
        return updated

    def _xder_reduce_old_buffer(self) -> None:
        if self.current_task <= 0 or self.buffer.is_empty() or not hasattr(self.buffer, "logits"):
            return
        cpt = int(self.cpt)
        examples_per_class = int(self.args.buffer_size) // ((int(self.current_task) + 1) * cpt)
        if examples_per_class <= 0:
            return

        all_data = self.buffer.get_all_data()
        buf_x, buf_y, buf_logits = all_data[0], all_data[1].long(), all_data[2]
        buf_task_labels = all_data[3].long() if len(all_data) > 3 else torch.div(buf_y, cpt, rounding_mode="floor")

        keep_x, keep_y, keep_logits, keep_task_labels = [], [], [], []
        for label in torch.unique(buf_y).tolist():
            idx = torch.nonzero(buf_y == int(label), as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            idx = idx[torch.randperm(idx.numel())[:examples_per_class]]
            keep_x.append(buf_x[idx])
            keep_y.append(buf_y[idx])
            keep_logits.append(buf_logits[idx])
            keep_task_labels.append(buf_task_labels[idx])

        self.buffer.empty()
        if hasattr(self.buffer, "set_protected_size"):
            self.buffer.set_protected_size(0)
        if keep_x:
            self.buffer.add_data(
                examples=torch.cat(keep_x).to(self.buffer.device),
                labels=torch.cat(keep_y).to(self.buffer.device),
                logits=torch.cat(keep_logits).to(self.buffer.device),
                task_labels=torch.cat(keep_task_labels).to(self.buffer.device),
            )

    def _xder_add_current_task_to_buffer(self, dataset, device: torch.device) -> None:
        cpt = int(self.cpt)
        remaining = int(self.args.buffer_size) - len(self.buffer)
        if remaining <= 0:
            return
        examples_per_class = remaining // cpt
        extra = remaining - examples_per_class * cpt
        quotas = torch.full((cpt,), examples_per_class, dtype=torch.long)
        if extra > 0:
            quotas[torch.randperm(cpt)[:extra]] += 1

        self.net.eval()
        with torch.no_grad():
            for data in dataset.train_loader:
                inputs, labels, not_aug_inputs = data[0], data[1], data[2]
                labels = labels.long().to(device)
                inputs = inputs.to(device, non_blocking=True)
                not_aug_inputs = not_aug_inputs.to(device, non_blocking=True)

                if bool((quotas <= 0).all()):
                    break

                outputs = self._forward_unbiased(inputs).detach()
                if self.current_task > 0:
                    outputs = self._xder_update_logits(outputs, outputs, labels, 0, self.current_task)

                flags = torch.zeros(labels.size(0), dtype=torch.bool, device=device)
                for i, label in enumerate(labels):
                    local = int(label.item()) % cpt
                    if 0 <= local < cpt and quotas[local] > 0:
                        flags[i] = True
                        quotas[local] -= 1

                if bool(flags.any()):
                    task_labels = torch.full((int(flags.sum().item()),), int(self.current_task), dtype=torch.long, device=device)
                    self.buffer.add_data(
                        examples=not_aug_inputs[flags].to(self.buffer.device),
                        labels=labels[flags].to(self.buffer.device),
                        logits=outputs[flags].to(self.buffer.device),
                        task_labels=task_labels.to(self.buffer.device),
                    )

    def _xder_update_future_past_logits(self, device: torch.device) -> None:
        if self.current_task <= 0 or self.buffer.is_empty() or not hasattr(self.buffer, "logits"):
            return
        batch = self.buffer.get_data(len(self.buffer), transform=self.transform, return_index=True, device=device)
        if len(batch) < 4:
            return
        buf_idx, buf_inputs, buf_labels, buf_logits = batch[0], batch[1], batch[2].long(), batch[3]
        with torch.no_grad():
            outputs = []
            batch_size = int(getattr(self.args, "batch_size", 128) or 128)
            for start in range(0, buf_inputs.size(0), batch_size):
                outputs.append(self._forward_unbiased(buf_inputs[start:start + batch_size]).detach())
            buf_outputs = torch.cat(outputs, dim=0)

        chosen = torch.div(buf_labels, int(self.cpt), rounding_mode="floor") < int(self.current_task)
        if bool(chosen.any()):
            updated = self._xder_update_logits(
                buf_logits[chosen],
                buf_outputs[chosen],
                buf_labels[chosen],
                self.current_task,
                self.n_tasks - self.current_task,
            )
            self.buffer.logits[buf_idx[chosen].to(self.buffer.device)] = updated.to(self.buffer.device)
            if hasattr(self.buffer, "task_labels"):
                self.buffer.task_labels[buf_idx[chosen].to(self.buffer.device)] = int(self.current_task)

    def _patchmix_batch(self, inputs: torch.Tensor) -> torch.Tensor:
        grid = int(self._patchmix_grid)
        if grid <= 1 or inputs.dim() != 4:
            return inputs
        mixed = inputs.clone()
        b, _, h, w = mixed.shape
        patch_h = h // grid
        patch_w = w // grid
        if patch_h <= 0 or patch_w <= 0:
            return inputs
        alpha = max(float(self._patchmix_beta), 1e-6)
        coords = []
        for i in range(grid):
            for j in range(grid):
                h0 = i * patch_h
                h1 = h if i == grid - 1 else (i + 1) * patch_h
                w0 = j * patch_w
                w1 = w if j == grid - 1 else (j + 1) * patch_w
                coords.append((h0, h1, w0, w1))

        source = inputs.clone()
        for n in range(b):
            perm = torch.randperm(len(coords), device=inputs.device).tolist()
            for dst_idx, src_idx in enumerate(perm):
                if float(torch.rand((), device=inputs.device).item()) >= self._patchmix_prob:
                    continue
                h0, h1, w0, w1 = coords[dst_idx]
                sh0, sh1, sw0, sw1 = coords[src_idx]
                lam = float(np.random.beta(alpha, alpha))
                mixed[n, :, h0:h1, w0:w1] = (
                    lam * source[n, :, h0:h1, w0:w1]
                    + (1.0 - lam) * source[n, :, sh0:sh1, sw0:sw1]
                )
        return mixed

    def _consolidate_buffer(self, device: torch.device) -> None:
        if self.buffer.is_empty() or self._balance_steps <= 0:
            return

        batch_size = int(getattr(self.args, "minibatch_size", 128) or 128)
        old_lrs = []
        for group in self.opt.param_groups:
            old_lrs.append(group.get("lr", None))
            if group.get("lr", None) is not None:
                group["lr"] = float(group["lr"]) * max(float(self._balance_lr_scale), 1e-6)

        was_training = self.net.training
        self.net.train()
        try:
            for _ in range(int(self._balance_steps)):
                replay = self._sample_replay(device, batch_size)
                if replay is None:
                    break
                replay_inputs, replay_labels, replay_targets = replay
                self.opt.zero_grad(set_to_none=True)
                replay_logits = self._forward_unbiased(replay_inputs)
                loss = F.cross_entropy(replay_logits, replay_labels)
                if replay_targets is not None and replay_targets.shape == replay_logits.shape:
                    loss = loss + 0.25 * self._der_weight * F.mse_loss(replay_logits, replay_targets)

                if self._buffer_augment in ("patchmix", "ricap_patchmix"):
                    patch_inputs = self._patchmix_batch(replay_inputs)
                    loss = loss + 0.5 * F.cross_entropy(
                        self._forward_unbiased(patch_inputs),
                        replay_labels,
                    )

                if self._buffer_augment in ("ricap", "ricap_patchmix"):
                    ricap_inputs, ricap_targets = self._ricap_batch(
                        replay_inputs,
                        replay_labels,
                        replay_logits.size(1),
                    )
                    loss = loss + 0.5 * self._soft_ce(
                        self._forward_unbiased(ricap_inputs),
                        ricap_targets,
                    )

                if self._buffer_augment == "soft_cutmix":
                    cutmix_inputs, cutmix_targets = self._soft_cutmix_batch(
                        replay_inputs,
                        replay_labels,
                        replay_logits.size(1),
                    )
                    loss = loss + 0.5 * self._soft_ce(
                        self._forward_unbiased(cutmix_inputs),
                        cutmix_targets,
                    )

                loss.backward()
                self.opt.step()
        finally:
            for group, lr in zip(self.opt.param_groups, old_lrs):
                if lr is not None:
                    group["lr"] = lr
            self.net.train(was_training)

    def _soft_cutmix_batch(self, inputs: torch.Tensor, labels: torch.Tensor, num_classes: int):
        """
        Standard CutMix on replay samples with area-weighted soft labels.
        This mixes two buffer images and uses a soft target:
            lam_adjusted * y_a + (1 - lam_adjusted) * y_b
        """
        if inputs.dim() != 4 or inputs.size(0) < 2:
            return inputs, F.one_hot(labels, num_classes=num_classes).float()

        alpha = max(float(getattr(self, "_patchmix_beta", 1.0)), 1e-6)
        lam = float(np.random.beta(alpha, alpha))

        b, c, h, w = inputs.shape
        perm = torch.randperm(b, device=inputs.device)

        bbx1, bby1, bbx2, bby2 = self._rand_bbox(inputs.size(), lam)

        mixed = inputs.clone()
        mixed[:, :, bbx1:bbx2, bby1:bby2] = inputs[perm, :, bbx1:bbx2, bby1:bby2]

        # Adjust lambda by the actual replaced area.
        cut_area = float((bbx2 - bbx1) * (bby2 - bby1))
        total_area = float(h * w)
        lam_adjusted = 1.0 - cut_area / max(total_area, 1.0)

        y_a = F.one_hot(labels, num_classes=num_classes).to(dtype=inputs.dtype, device=inputs.device)
        y_b = F.one_hot(labels[perm], num_classes=num_classes).to(dtype=inputs.dtype, device=inputs.device)

        soft_targets = lam_adjusted * y_a + (1.0 - lam_adjusted) * y_b

        return mixed, soft_targets


    def _ricap_batch(self, inputs: torch.Tensor, labels: torch.Tensor, num_classes: int):
        if inputs.dim() != 4 or inputs.size(0) < 4:
            return inputs, F.one_hot(labels, num_classes=num_classes).float()
        beta = max(float(self._ricap_beta), 1e-6)
        b, _, h, w = inputs.shape
        w_cut = int(np.round(w * np.random.beta(beta, beta)))
        h_cut = int(np.round(h * np.random.beta(beta, beta)))
        w_cut = min(max(w_cut, 1), w - 1)
        h_cut = min(max(h_cut, 1), h - 1)
        crops = [
            (0, h_cut, 0, w_cut),
            (0, h_cut, w_cut, w),
            (h_cut, h, 0, w_cut),
            (h_cut, h, w_cut, w),
        ]
        mixed = torch.empty_like(inputs)
        soft = torch.zeros((b, num_classes), dtype=inputs.dtype, device=inputs.device)
        for h0, h1, w0, w1 in crops:
            perm = torch.randperm(b, device=inputs.device)
            mixed[:, :, h0:h1, w0:w1] = inputs[perm, :, h0:h1, w0:w1]
            weight = float((h1 - h0) * (w1 - w0)) / float(h * w)
            soft += weight * F.one_hot(labels[perm], num_classes=num_classes).to(dtype=inputs.dtype)
        return mixed, soft

    def _sample_replay(self, device: torch.device, size: int):
        if self.buffer.is_empty():
            return None
        size = max(1, int(size))
        try:
            batch = self.buffer.get_balanced_data(size, transform=self.transform)
            inputs, labels = batch[0].to(device), batch[1].long().to(device)
            logits = batch[2].to(device) if len(batch) > 2 else None
        except Exception:
            batch = self.buffer.get_data(size, transform=self.transform, device=device)
            inputs, labels = batch[0], batch[1].long()
            logits = batch[2].to(device) if len(batch) > 2 else None
        if inputs.numel() == 0 or labels.numel() == 0:
            return None
        return inputs, labels, logits

    def _balanced_buffer_add(self, examples: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor) -> None:
        if examples is None or examples.numel() == 0:
            return
        examples = examples.detach().to(self.buffer.device)
        labels = labels.detach().long().to(self.buffer.device)
        logits = logits.detach().to(self.buffer.device)

        if not hasattr(self.buffer, "examples") or len(self.buffer) < int(self.buffer.buffer_size):
            self.buffer.add_data(examples=examples, labels=labels, logits=logits)
            return

        filled = len(self.buffer)
        for i in range(examples.size(0)):
            label = labels[i]
            labels_now = self.buffer.labels[:filled].long()
            classes = torch.unique(torch.cat((labels_now.detach().cpu(), label.detach().cpu().view(1)))).tolist()
            quota = max(1, int(np.ceil(float(self.buffer.buffer_size) / float(max(1, len(classes))))))
            same = torch.nonzero(labels_now == label, as_tuple=False).view(-1)
            if same.numel() >= quota:
                if same.numel() == 0:
                    continue
                target = same[torch.randint(same.numel(), (1,), device=same.device)].item()
            else:
                uniq, cnt = torch.unique(labels_now, return_counts=True)
                over_mask = cnt > quota
                if bool(over_mask.any()):
                    replace_scores = cnt.clone()
                    replace_scores[~over_mask] = -1
                    replace_class = uniq[replace_scores.argmax()]
                else:
                    replace_class = uniq[cnt.argmax()]
                candidates = torch.nonzero(labels_now == replace_class, as_tuple=False).view(-1)
                target = candidates[torch.randint(candidates.numel(), (1,), device=candidates.device)].item()
            self.buffer.examples[target] = examples[i]
            self.buffer.labels[target] = label
            self.buffer.logits[target] = logits[i]


    def _make_current_model_rded_scorer(self, device: torch.device) -> nn.Module:
        base = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net
        scorer_base = copy.deepcopy(base).to(device)
        scorer_base.eval()
        for p in scorer_base.parameters():
            p.requires_grad_(False)
        mean, std = self._infer_dataset_norm_stats()
        output_perm = None

        if self._tinyimg_cur_to_rded is not None:
            output_perm = torch.tensor(
                _TINYIMG_RDED_TO_MAMMOTH,
                dtype=torch.long,
                device=device,
            )

        scorer = _CurrentModelRDEDScorer(
            scorer_base,
            mean,
            std,
            output_perm=output_perm,
        ).to(device)
        scorer.eval()
        return scorer


    def _get_rded_protected_budget(self) -> int:
        budget = int(getattr(self, "_rded_protected_budget", 0))
        if budget <= 0:
            budget = int(getattr(self.args, "buffer_size", 0))
        return max(1, min(budget, int(getattr(self.buffer, "buffer_size", self.args.buffer_size))))


    def _adaptive_target_counts(self, seen_classes: List[int], budget: int) -> Dict[int, int]:
        """
        Return target count per seen class so protected buffer is full from task 1.
        Example CIFAR-100, budget=500:
        task1 10 classes -> 50/class
        task2 20 classes -> 25/class
        task3 30 classes -> 16 or 17/class
        final 100 classes -> 5/class
        """
        seen_classes = sorted(int(c) for c in seen_classes)
        if not seen_classes:
            return {}

        base = int(budget) // len(seen_classes)
        rem = int(budget) - base * len(seen_classes)

        counts = {c: base for c in seen_classes}

        # Give remainder slots to earlier classes deterministically.
        # This only matters for tasks like 30 classes where 500 is not divisible by 30.
        for c in seen_classes[:rem]:
            counts[c] += 1

        return counts


    def _first_indices_for_class(self, ys: torch.Tensor, c: int, n: int) -> torch.Tensor:
        if ys is None or ys.numel() == 0 or n <= 0:
            return torch.empty(0, dtype=torch.long, device=self.buffer.device)

        idx = torch.nonzero(ys.long() == int(c), as_tuple=False).view(-1)
        if idx.numel() == 0:
            return idx
        return idx[:int(n)]


    def _get_old_protected_pack(self):
        prot_filled = min(
            int(getattr(self.buffer, "_protected_filled", 0)),
            int(getattr(self.buffer, "protected_size", 0)),
        )

        if prot_filled <= 0:
            return None, None, None, None

        old_x = self.buffer.examples[:prot_filled].detach().clone()
        old_y = self.buffer.labels[:prot_filled].detach().long().clone()

        old_logits = None
        if hasattr(self.buffer, "logits") and self.buffer.logits is not None and self.buffer.logits.numel() > 0:
            old_logits = self.buffer.logits[:prot_filled].detach().clone()

        old_task_labels = None
        if hasattr(self.buffer, "task_labels") and self.buffer.task_labels is not None:
            old_task_labels = self.buffer.task_labels[:prot_filled].detach().long().clone()

        return old_x, old_y, old_logits, old_task_labels


    def _rebuild_protected_with_targets(
        self,
        old_x,
        old_y,
        old_logits,
        old_task_labels,
        new_x,
        new_y,
        new_logits,
        target_counts: Dict[int, int],
        device: torch.device,
    ) -> None:
        """
        Rebuild protected buffer from old + new crops.
        For each class, keep first target_count samples.
        Since RDED output order is score-ranked, this keeps top crops.
        """
        budget = self._get_rded_protected_budget()

        parts_x, parts_y, parts_logits, parts_task = [], [], [], []

        for c in sorted(target_counts.keys()):
            need = int(target_counts[c])
            if need <= 0:
                continue

            # Prefer old samples for old classes, preserving their current score order.
            if old_x is not None and old_y is not None:
                idx_old = self._first_indices_for_class(old_y.to(self.buffer.device), c, need)
            else:
                idx_old = torch.empty(0, dtype=torch.long, device=self.buffer.device)

            take_old = min(int(idx_old.numel()), need)

            if take_old > 0:
                idx_old = idx_old[:take_old]
                idx_old_x = idx_old.to(old_x.device)

                parts_x.append(old_x.index_select(0, idx_old_x).to(self.buffer.device))
                parts_y.append(old_y.index_select(0, idx_old_x.to(old_y.device)).to(self.buffer.device))

                if old_logits is not None:
                    parts_logits.append(
                        old_logits.index_select(0, idx_old_x.to(old_logits.device)).to(self.buffer.device)
                    )

                if old_task_labels is not None:
                    parts_task.append(
                        old_task_labels.index_select(0, idx_old_x.to(old_task_labels.device)).to(self.buffer.device)
                    )
                else:
                    parts_task.append(torch.full((take_old,), int(self.current_task), dtype=torch.long, device=self.buffer.device))

            remain = need - take_old

            # For current/new classes, take new RDED crops.
            if remain > 0 and new_x is not None and new_y is not None:
                idx_new = self._first_indices_for_class(new_y.to(self.buffer.device), c, remain)
                take_new = min(int(idx_new.numel()), remain)

                if take_new > 0:
                    idx_new = idx_new[:take_new]
                    idx_new_x = idx_new.to(new_x.device)

                    parts_x.append(new_x.index_select(0, idx_new_x).to(self.buffer.device))
                    parts_y.append(new_y.index_select(0, idx_new_x.to(new_y.device)).to(self.buffer.device))

                    if new_logits is not None:
                        parts_logits.append(
                            new_logits.index_select(0, idx_new_x.to(new_logits.device)).to(self.buffer.device)
                        )

                    parts_task.append(torch.full((take_new,), int(self.current_task), dtype=torch.long, device=self.buffer.device))

        if not parts_x:
            return

        packed_x = torch.cat(parts_x, dim=0)[:budget]
        packed_y = torch.cat(parts_y, dim=0).long()[:budget]

        packed_logits = None
        if parts_logits:
            packed_logits = torch.cat(parts_logits, dim=0)[:budget]

        packed_task = None
        if parts_task:
            packed_task = torch.cat(parts_task, dim=0).long()[:budget]

        # Reset protected region.
        self.buffer.set_protected_size(budget)
        self.buffer._protected_filled = 0

        try:
            if packed_logits is not None:
                self.buffer.add_data_protected(examples=packed_x, labels=packed_y, logits=packed_logits)
            else:
                self.buffer.add_data_protected(examples=packed_x, labels=packed_y)
        except TypeError:
            self.buffer.add_data_protected(examples=packed_x, labels=packed_y)

        # Manually restore logits if ProtectedBuffer does not accept logits.
        if packed_logits is not None:
            if not hasattr(self.buffer, "logits") or self.buffer.logits is None or self.buffer.logits.numel() == 0:
                self.buffer.logits = torch.zeros(
                    int(self.buffer.buffer_size),
                    packed_logits.size(1),
                    dtype=packed_logits.dtype,
                    device=self.buffer.device,
                )

            self.buffer.logits[:packed_logits.size(0)] = packed_logits.to(self.buffer.device)

        if packed_task is not None and hasattr(self.buffer, "task_labels"):
            self.buffer.task_labels[:packed_task.size(0)] = packed_task.to(self.buffer.device)

        if self._rded_debug:
            uniq, cnt = torch.unique(packed_y.detach().cpu(), return_counts=True)
            counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
            print(
                "[ErRDED-DEBUG] adaptive RDED protected rebuild:",
                f"budget={budget}",
                f"filled={packed_x.size(0)}",
                f"counts_head={list(counts.items())[:20]}",
                flush=True,
            )



    def _add_rded_current_task_to_protected_buffer(self, dataset, device: torch.device) -> None:
        """
        Distill the just-finished task with RDED and write the resulting cropped/RDED images
        into the protected part of the buffer. No raw not_aug_inputs are stored here.
        """
        if self._rded is None:
            raise RuntimeError("RDED distiller was not initialized.")

        try:
            raw_ds = self._extract_indexable_train_ds(dataset)
        except Exception:
            raw_ds = getattr(dataset, "train_dataset", None) or dataset

        distill_ds: Dataset = self._XYDataset(raw_ds)
        tinyimg_label_map = False

        try:
            if hasattr(self.dataset, "get_offsets"):
                start_c, end_c = self.dataset.get_offsets(getattr(self, "current_task", None))
                max_local = end_c - start_c - 1
                seen_local = self._seen_classes(distill_ds, device)
                if seen_local and max(seen_local) <= max_local:
                    distill_ds = self._LabelOffsetDataset(distill_ds, offset=start_c)
        except Exception:
            pass

        # IMPORTANT:
        # Keep a Mammoth-label version for adaptive quota / buffer rebuild.
        distill_ds_mammoth = distill_ds
        current_classes_mammoth = self._seen_classes(distill_ds_mammoth, device)
        current_classes_mammoth = sorted(int(c) for c in current_classes_mammoth)

        # Use a separate RDED-label version only for RDED distillation.
        distill_ds_rded = distill_ds_mammoth

        if self._tinyimg_cur_to_rded is not None and not self._rded_identity:
            self._ensure_tinyimg_mapping(distill_ds_mammoth, device, current_classes_mammoth)
            distill_ds_rded = self._LabelMapDataset(distill_ds_mammoth, self._tinyimg_cur_to_rded)
            tinyimg_label_map = True

        old_x, old_y, old_logits, old_task_labels = self._get_old_protected_pack()

        current_classes = current_classes_mammoth

        if self._rded_adaptive_quota:
            budget = self._get_rded_protected_budget()

            old_classes = []
            if old_y is not None and old_y.numel() > 0:
                old_classes = [int(c) for c in torch.unique(old_y.detach().cpu()).tolist()]

            seen_after = sorted(set(old_classes).union(current_classes))
            target_counts = self._adaptive_target_counts(seen_after, budget)

            per_class = max([target_counts.get(c, 0) for c in current_classes] + [0])
        else:
            target_counts = None
            per_class = int(self._rded_per_class)

        if per_class <= 0:
            return

        rded_teacher = self._make_current_model_rded_scorer(device)
        self._rded.cfg["teacher_model"] = rded_teacher
        try:
            synth_ds = self._rded.distill(
                distill_ds_rded,
                per_class=per_class,
                device=str(device),
            )
        finally:
            self._rded.cfg.pop("teacher_model", None)
            del rded_teacher
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if len(synth_ds) == 0:
            return

        xs = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
        ys = torch.tensor([int(synth_ds[i][1]) for i in range(len(synth_ds))], dtype=torch.long)

        if tinyimg_label_map and self._tinyimg_rded_to_cur is not None:
            ys = self._tinyimg_rded_to_cur[ys]
            if int((ys < 0).any().item()):
                raise RuntimeError("TinyImageNet: some distilled labels could not be mapped back to current ids.")

        # Match Mammoth dataset resolution if the RDED backend returned a different size.
        try:
            sample = raw_ds[0]
            if isinstance(sample, (tuple, list)) and len(sample) >= 1:
                sample_x = sample[0]
            elif isinstance(sample, dict):
                sample_x = sample.get("input") or sample.get("data") or sample.get("x") or sample.get("image")
            else:
                sample_x = sample
            if isinstance(sample_x, torch.Tensor) and sample_x.dim() == 3 and xs.dim() == 4:
                H, W = sample_x.shape[-2], sample_x.shape[-1]
                if xs.shape[-2] != H or xs.shape[-1] != W:
                    xs = F.interpolate(xs, size=(H, W), mode="bilinear", align_corners=False)
        except Exception:
            pass

        current_filled = int(getattr(self.buffer, "_protected_filled", 0))
        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))

        if self._rded_adaptive_quota:
            write_n = int(xs.size(0))
        else:
            free = max(0, capacity - current_filled)
            if free <= 0:
                if self._rded_debug:
                    print("[ErRDED-DEBUG] protected buffer is full; skipping new RDED samples.")
                return

            write_n = min(int(xs.size(0)), free)
            if write_n < xs.size(0) and self._rded_debug:
                print(f"[ErRDED-DEBUG] truncating RDED samples {xs.size(0)} -> {write_n} due to protected capacity.")

        xs = xs[:write_n].detach()
        ys = ys[:write_n].detach().long()

        # Store DER targets from the current model on the RDED images.
        was_training = self.net.training
        self.net.eval()
        logits_chunks = []
        with torch.no_grad():
            bs = int(getattr(self.args, "batch_size", 128) or 128)
            for st in range(0, write_n, bs):
                xb_raw = xs[st:st + bs].to(device, non_blocking=True)
                xb = apply_transform(xb_raw, transform=self.transform)
                out = self._forward_unbiased(xb).detach()
                logits_chunks.append(out)
            logits_add = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty(0, device=device)
            if self.current_task > 0 and logits_add.numel() > 0:
                logits_add = self._xder_update_logits(
                    logits_add,
                    logits_add,
                    ys.to(device),
                    0,
                    self.current_task,
                )
        self.net.train(was_training)

        xs_add = xs.to(self.buffer.device, non_blocking=True)
        ys_add = ys.to(self.buffer.device, non_blocking=True)
        logits_add = logits_add.to(self.buffer.device, non_blocking=True)

        if self._rded_adaptive_quota:
            self._rebuild_protected_with_targets(
                old_x=old_x,
                old_y=old_y,
                old_logits=old_logits,
                old_task_labels=old_task_labels,
                new_x=xs_add,
                new_y=ys_add,
                new_logits=logits_add,
                target_counts=target_counts,
                device=device,
            )
            return

        target_protected = current_filled + write_n
        if hasattr(self.buffer, "set_protected_size"):
            self.buffer.set_protected_size(target_protected)

        # Prefer the protected-buffer API. Some versions do not accept logits,
        # so write logits manually after adding examples/labels.
        try:
            self.buffer.add_data_protected(examples=xs_add, labels=ys_add, logits=logits_add)
        except TypeError:
            self.buffer.add_data_protected(examples=xs_add, labels=ys_add)

        if not hasattr(self.buffer, "logits") or self.buffer.logits is None or self.buffer.logits.numel() == 0:
            self.buffer.logits = torch.zeros(
                capacity,
                logits_add.size(1),
                device=self.buffer.device,
                dtype=logits_add.dtype,
            )
        elif self.buffer.logits.size(1) != logits_add.size(1):
            new_logits = torch.zeros(
                capacity,
                logits_add.size(1),
                device=self.buffer.device,
                dtype=logits_add.dtype,
            )
            keep = min(self.buffer.logits.size(0), new_logits.size(0))
            keep_c = min(self.buffer.logits.size(1), new_logits.size(1))
            new_logits[:keep, :keep_c] = self.buffer.logits[:keep, :keep_c].to(new_logits.device)
            self.buffer.logits = new_logits

        self.buffer.logits[current_filled:target_protected] = logits_add[:write_n]

        if hasattr(self.buffer, "task_labels"):
            self.buffer.task_labels[current_filled:target_protected] = int(self.current_task)

        if self._rded_debug:
            uniq, cnt = torch.unique(ys_add.detach().cpu(), return_counts=True)
            counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
            print(
                f"[ErRDED-DEBUG] added RDED protected samples={write_n} "
                f"protected={target_protected}/{capacity} counts={counts}"
            )


    def _copy_current_model_as_teacher(self, device: torch.device) -> None:
        """
        Save a frozen snapshot of the current model as the KD teacher.
        This replaces the old pretrained/RDED teacher.
        """
        base = self.net.model if isinstance(self.net, _RDEDLogitBiasWrapper) else self.net
        teacher = copy.deepcopy(base).to(device)
        teacher.eval()

        for p in teacher.parameters():
            p.requires_grad_(False)

        self._teacher_model = teacher

        if self._rded_debug:
            print(
                f"[ErRDED-DEBUG] updated current-model KD teacher after task {self.current_task}",
                flush=True,
            )

    def _get_teacher_model(self, device: torch.device) -> Optional[nn.Module]:
        """
        Current-model KD teacher only.
        No pretrained teacher, no RDED pretrained checkpoint.
        """
        if self._teacher_model is None:
            return None

        self._teacher_model = self._teacher_model.to(device)
        self._teacher_model.eval()
        return self._teacher_model

    def _compute_current_model_kd_loss(
        self,
        replay_inputs: torch.Tensor,
        temperature: float,
        teacher: Optional[nn.Module] = None,
    ) -> Optional[torch.Tensor]:
        """
        KD replay using frozen previous-task current model.
        Distill only old classes, because the teacher snapshot should only be trusted
        on classes learned before the current task.
        """
        device = replay_inputs.device

        teacher = teacher or self._get_teacher_model(device)
        if teacher is None:
            return None

        limit = int(getattr(self, "n_past_classes", 0))
        if limit <= 0:
            return None

        with torch.no_grad():
            teacher_logits = teacher(replay_inputs)

        student_logits = self._forward_unbiased(replay_inputs)

        old_classes = torch.arange(0, limit, device=device)

        teacher_sub = teacher_logits[:, old_classes]
        student_sub = student_logits[:, old_classes]

        soft_targets = F.softmax(teacher_sub / temperature, dim=1)
        student_log_probs = F.log_softmax(student_sub / temperature, dim=1)

        kd_loss = self._kd_criterion(student_log_probs, soft_targets)
        kd_loss = kd_loss * (temperature * temperature)


        return kd_loss


    def end_task(self, dataset) -> None:
        device = next(self.net.parameters()).device
        was_training = self.net.training

        if self._store_raw_replay:
            self._xder_reduce_old_buffer()
            self._xder_add_current_task_to_buffer(dataset, device)
        else:
            self._add_rded_current_task_to_protected_buffer(dataset, device)

        self._xder_update_future_past_logits(device)

        if int(getattr(self, "_balance_steps", 0)) > 0:
            self._consolidate_buffer(device)

        self.update_counter = torch.zeros(
            int(getattr(self.args, "buffer_size", 0) or 0),
            device=self.buffer.device,
        )
        self.net.train(was_training)

        if self._rded_debug:
            try:
                labels_tensor = getattr(self.buffer, "labels", None)
                if labels_tensor is not None:
                    labels_cpu = labels_tensor[:len(self.buffer)].detach().cpu()
                    uniq, cnt = torch.unique(labels_cpu, return_counts=True)
                    counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
                    prot = int(getattr(self.buffer, "_protected_filled", getattr(self.buffer, "protected_size", 0)))
                    print(
                        f"[ErRDED-DEBUG] buffer counts={counts} "
                        f"buffer_len={len(self.buffer)} protected_filled={prot}"
                    )
            except Exception as e:
                print(f"[ErRDED-DEBUG] count computation failed: {e}")

        if int(getattr(self.args, "rded_use_slca_ca", 0)):
            self._compute_slca_stats_current_task(dataset, device)
            if int(getattr(self, "current_task", 0)) > 0:
                self._stage2_slca_classifier_alignment(device)

        try:
            super().end_task(dataset)
        except Exception:
            pass

    def _reset_optimizer_for_slow_learner(self) -> None:
        """Use a small LR for the pretrained backbone and normal LR for the head."""
        backbone_params = []
        head_params = []
        head_keywords = ("head", "classifier", "fc")

        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name.lower() for k in head_keywords):
                head_params.append(p)
            else:
                backbone_params.append(p)

        if len(head_params) == 0:
            print(
                "[SLOW-LEARNER WARNING] No classifier/head parameters found. "
                "All trainable params will use backbone LR.",
                flush=True,
            )

        backbone_lr = float(getattr(self.args, "rded_backbone_lr", 1e-4))
        head_lr = getattr(self.args, "rded_head_lr", None)
        head_lr = float(getattr(self.args, "lr", 0.001) if head_lr is None else head_lr)

        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            param_groups.append({"params": head_params, "lr": head_lr})

        opt_name = str(getattr(self.args, "optimizer", "sgd")).lower()
        weight_decay = float(getattr(self.args, "optim_wd", 0.0))
        momentum = float(getattr(self.args, "optim_mom", 0.0))
        nesterov = bool(getattr(self.args, "optim_nesterov", False))

        if opt_name == "sgd":
            self.opt = torch.optim.SGD(
                param_groups, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov
            )
        elif opt_name == "adam":
            self.opt = torch.optim.Adam(param_groups, weight_decay=weight_decay)
        elif opt_name == "adamw":
            self.opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer for slow learner: {opt_name}")

        print(
            "[SLOW-LEARNER]",
            f"optimizer={opt_name}",
            f"backbone_params={sum(p.numel() for p in backbone_params)}",
            f"head_params={sum(p.numel() for p in head_params)}",
            f"backbone_lr={backbone_lr}",
            f"head_lr={head_lr}",
            flush=True,
        )

    def _compute_stored_logit_kd_loss(
        self,
        replay_inputs: torch.Tensor,
        stored_logits: torch.Tensor,
        stored_task_labels: Optional[torch.Tensor],
        temperature: float,
    ) -> Optional[torch.Tensor]:
        """
        KD using logits stored when each replay sample entered the buffer.

        Each sample only distills over classes that were seen when that sample
        was stored. Unseen classes are unknown, not zero-probability.
        """
        if stored_logits is None or stored_logits.dim() != 2:
            return None

        if replay_inputs.size(0) == 0:
            return None

        student_logits = self._forward_unbiased(replay_inputs)

        cpt = int(getattr(self, "cpt", 0) or 0)
        if cpt <= 0:
            return None

        max_classes = min(student_logits.size(1), stored_logits.size(1))

        # If buffer returns task_labels, use them.
        # Otherwise infer storage task from hard label outside this function is better,
        # but this fallback keeps the function safe.
        if stored_task_labels is None:
            return None

        stored_task_labels = stored_task_labels.long().to(replay_inputs.device)

        losses = []
        weights = []

        for t in torch.unique(stored_task_labels).tolist():
            t = int(t)
            mask = stored_task_labels == t

            if not bool(mask.any()):
                continue

            limit = min((t + 1) * cpt, max_classes)

            if limit <= 0:
                continue

            student_sub = student_logits[mask, :limit]
            teacher_sub = stored_logits[mask, :limit].detach()

            soft_targets = F.softmax(teacher_sub / temperature, dim=1)
            student_log_probs = F.log_softmax(student_sub / temperature, dim=1)

            kd = self._kd_criterion(student_log_probs, soft_targets)

            losses.append(kd * int(mask.sum().item()))
            weights.append(int(mask.sum().item()))

        if not losses:
            return None

        return torch.stack(losses).sum() / float(sum(weights))

    def _paper_replay_soft_loss(
        self,
        student_logits: torch.Tensor,
        stored_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Paper-style replay loss.

        The paper trains the model on stored memory samples using a soft target.
        Here, stored_logits are the stored replay targets. We convert them to
        a soft distribution and use KL loss.
        """
        temp = max(float(self._paper_loss_temp), 1e-6)

        max_c = min(student_logits.size(1), stored_logits.size(1))
        student_sub = student_logits[:, :max_c]
        stored_sub = stored_logits[:, :max_c].detach()

        soft_targets = F.softmax(stored_sub / temp, dim=1)
        student_log_probs = F.log_softmax(student_sub / temp, dim=1)

        return F.kl_div(student_log_probs, soft_targets, reduction="batchmean") * (temp * temp)


    def observe(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        kwargs.pop("task_id", None)

        device = self._get_device()
        self.opt.zero_grad(set_to_none=True)
        logits = self._forward_unbiased(inputs)
        labels = labels.long()

        start, end = int(self.n_past_classes), int(self.n_seen_classes)
        local_labels = labels - start
        if start >= 0 and end > start and bool(((local_labels >= 0) & (local_labels < (end - start))).all()):
            loss = self.loss(logits[:, start:end], local_labels)
        else:
            loss = self.loss(logits, labels)

        buf_outputs = None
        buf_labels = None
        if not self.buffer.is_empty() and hasattr(self.buffer, "logits"):
            batch = self.buffer.get_data(
                int(getattr(self.args, "minibatch_size", 128)),
                transform=self.transform,
                return_index=True,
                device=device,
            )
            if len(batch) >= 4:
                buf_idx, buf_inputs, buf_labels, buf_logits = (
                    batch[0], batch[1], batch[2].long(), batch[3]
                )
                buf_outputs = self._forward_unbiased(buf_inputs)

                if float(self._der_weight) != 0.0:
                    loss = loss + self._der_weight * F.mse_loss(buf_outputs, buf_logits)

                if float(self._paper_loss_weight) != 0.0:
                    loss = loss + self._paper_loss_weight * self._paper_replay_soft_loss(
                        buf_outputs,
                        buf_logits,
                    )
                if int(self.n_past_classes) > 0:
                    past_mask = buf_labels < int(self.n_past_classes)
                    if bool(past_mask.any()):
                        loss = loss + self._replay_ce_weight * self.loss(
                            buf_outputs[past_mask, :int(self.n_past_classes)],
                            buf_labels[past_mask],
                        )

                with torch.no_grad():
                    chosen = torch.div(buf_labels, int(self.cpt), rounding_mode="floor") < int(self.current_task)
                    if bool(chosen.any()):
                        idx_dev = buf_idx[chosen].to(self.update_counter.device)
                        self.update_counter[idx_dev] += 1
                        keep = torch.rand_like(idx_dev.float()) * self.update_counter[idx_dev] < 1
                        if bool(keep.any()):
                            chosen_idx = torch.nonzero(chosen, as_tuple=False).view(-1)[keep]
                            updated = self._xder_update_logits(
                                buf_logits[chosen_idx],
                                buf_outputs.detach()[chosen_idx],
                                buf_labels[chosen_idx],
                                self.current_task,
                                self.n_tasks - self.current_task,
                            )
                            self.buffer.logits[buf_idx[chosen_idx].to(self.buffer.device)] = updated.to(self.buffer.device)
                            if hasattr(self.buffer, "task_labels"):
                                self.buffer.task_labels[buf_idx[chosen_idx].to(self.buffer.device)] = int(self.current_task)

        if self._future_constraint and int(self.current_task) < int(self.n_tasks) - 1:
            bad_head = logits[:, int(self.n_seen_classes):]
            good_head = logits[:, start:end]
            if buf_outputs is not None and buf_labels is not None:
                buf_task = torch.div(buf_labels, int(self.cpt), rounding_mode="floor")
                split_outputs = torch.stack(buf_outputs.split(int(self.cpt), 1), 1)
                valid_task = (buf_task >= 0) & (buf_task < split_outputs.size(1))
                if bool(valid_task.any()):
                    buf_good = split_outputs[
                        torch.arange(buf_outputs.size(0), device=device)[valid_task],
                        buf_task[valid_task],
                    ]
                    good_head = torch.cat([good_head, buf_good], dim=0)
                    bad_head = torch.cat([bad_head, buf_outputs[valid_task, int(self.n_seen_classes):]], dim=0)
            if bad_head.numel() > 0 and good_head.numel() > 0:
                constr = bad_head.max(1).values + self._constr_margin - good_head.max(1).values
                mask = constr > 0
                if bool(mask.any()):
                    loss = loss + self._constr_eta * constr[mask].mean()

        if self._past_constraint and int(self.current_task) > 0 and start > 0 and end > start:
            probs = F.softmax(logits[:, :end], dim=1)
            bad_head = probs[:, :start]
            good_head = probs[:, start:end]
            constr = bad_head.max(1).values.detach() + self._constr_margin - good_head.max(1).values
            mask = constr > 0
            if bool(mask.any()):
                loss = loss + self._constr_eta * constr[mask].mean()

        loss.backward()
        self.opt.step()
        return float(loss.detach().item())

    def _mix_aug(self, images: torch.Tensor) -> torch.Tensor:
        """
        Device-safe implementation of RDED-style mix augmentation
        """
        mix_type = getattr(self._kd_mix_cfg, "mix_type", None)
        if mix_type is None or mix_type == "none":
            return images

        if mix_type == "mixup":
            alpha = float(getattr(self._kd_mix_cfg, "mixup", 0.0))
            if alpha <= 0:
                return images
            lam = float(np.random.beta(alpha, alpha))
            index = torch.randperm(images.size(0), device=images.device)
            return lam * images + (1.0 - lam) * images[index]

        if mix_type == "cutmix":
            alpha = float(getattr(self._kd_mix_cfg, "cutmix", 0.0))
            if alpha <= 0:
                return images
            lam = float(np.random.beta(alpha, alpha))
            index = torch.randperm(images.size(0), device=images.device)
            bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)
            mixed = images.clone()
            mixed[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
            return mixed

        return images

    @staticmethod
    def _rand_bbox(size, lam: float):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        return bbx1, bby1, bbx2, bby2