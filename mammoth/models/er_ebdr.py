from __future__ import annotations
from contextlib import nullcontext
import copy
import inspect
from typing import Any, Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as tv_transforms

from .er import Er
from datasets.utils.continual_dataset import MammothDatasetWrapper
from utils.buffer import Buffer
from utils.protected_buffer import ProtectedBuffer
from utils.augmentations import apply_transform
from cl_utils.ebdr_adapter import EBDRDistiller
from cl_utils.replay_synthesis import ShufflePatches, _sample_synthesis_candidates


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _unwrap_mammoth_dataset(dataset):
    while isinstance(dataset, MammothDatasetWrapper):
        dataset = dataset.dataset
    return dataset


def _set_raw_dataset_skip_not_aug(dataset, flag: bool) -> None:
    dataset = _unwrap_mammoth_dataset(dataset)
    if hasattr(dataset, "skip_not_aug"):
        dataset.skip_not_aug = flag


_TINYIMG_EBDR_TO_MAMMOTH = [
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
_TINYIMG_MAMMOTH_TO_EBDR = [0] * 200
for _idx_ebdr, _idx_mammoth in enumerate(_TINYIMG_EBDR_TO_MAMMOTH):
    _TINYIMG_MAMMOTH_TO_EBDR[_idx_mammoth] = _idx_ebdr

class _EBDRLogitBiasWrapper(nn.Module):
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




class _CurrentModelEBDRScorer(nn.Module):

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

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.size(1) == 3 and self.ds_mean is not None and self.ds_std is not None:
            x_raw = x * self.im_std.to(device=x.device, dtype=x.dtype) + self.im_mean.to(device=x.device, dtype=x.dtype)
            x = (x_raw - self.ds_mean.to(device=x.device, dtype=x.dtype)) / self.ds_std.to(device=x.device, dtype=x.dtype)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(self._normalize_input(x))
        if isinstance(out, (tuple, list)):
            out = out[0]

        # TinyImageNet: convert Mammoth logit order -> EBDR logit order.
        if self.output_perm is not None and out.dim() == 2 and out.size(1) == self.output_perm.numel():
            out = out[:, self.output_perm.to(device=out.device)]

        return out

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalize_input(x)
        if "returnt" in inspect.signature(self.model.forward).parameters:
            return self.model(x, returnt="features")
        if hasattr(self.model, "forward_features"):
            return self.model.forward_features(x)
        if hasattr(self.model, "features"):
            return self.model.features(x)
        return self.model(x)

class ErEBDR(Er):
    NAME = "er_ebdr"

    @staticmethod
    def get_parser(parser):
        parser = Er.get_parser(parser)
        g = parser.add_argument_group("EBDR")
        g.add_argument("--ebdr_interaction_energy", type=int, default=0)
        g.add_argument("--ebdr_interaction_lambda", type=float, default=0.05)
        g.add_argument("--ebdr_interaction_pool_mult", type=float, default=2.0)
        g.add_argument("--ebdr_interaction_temp", type=float, default=2.0)
        g.add_argument("--ebdr_interaction_steps", type=int, default=5)
        g.add_argument(
            "--ebdr_target_mode",
            type=str,
            default="composite",
            choices=["composite", "patch_avg"],
            help="composite = old target f(composite); patch_avg = official EBDR target mean_s f(patch_s).",
        )
        g.add_argument("--ebdr_seen_ce_weight", type=float, default=0.0)
        g.add_argument("--ebdr_current_seen_ce_weight", type=float, default=0.0)
        g.add_argument("--ebdr_replay_seen_ce_weight", type=float, default=0.0)
        g.add_argument("--ebdr_teacher_dataset", type=str, default="cifar100")
        g.add_argument("--ebdr_paper_loss_weight", type=float, default=0.0)
        g.add_argument("--ebdr_paper_loss_temp", type=float, default=2.0)
        g.add_argument("--ebdr_paper_loss_past_only", type=int, choices=(0, 1), default=0)

        g.add_argument("--ebdr_use_slow_learner", type=int, default=0)
        g.add_argument("--ebdr_backbone_lr", type=float, default=1e-4)
        g.add_argument("--ebdr_head_lr", type=float, default=None)
        g.add_argument("--ebdr_adaptive_quota", type=int, default=0)
        g.add_argument("--ebdr_protected_budget", type=int, default=0)
        g.add_argument(
            "--ebdr_store_raw_selected",
            type=int,
            default=0,
            help="If 1, use EBDR crop scoring to select samples, but store the original raw images.",
        )
        g.add_argument("--ebdr_gather_limit", type=int, default=None)
        g.add_argument("--ebdr_root", type=str, required=True)
        g.add_argument("--ebdr_bridge_rel", type=str, default="scripts/ebdr_bridge.py")
        g.add_argument("--ebdr_per_class", type=int, default=10)
        g.add_argument("--ebdr_iters", type=int, default=500)
        g.add_argument("--ebdr_lr", type=float, default=0.1)
        g.add_argument("--ebdr_augment", type=int, default=1)
        g.add_argument("--ebdr_seed", type=int, default=1)
        g.add_argument("--ebdr_gather_bs", type=int, default=256)
        g.add_argument("--ebdr_gather_workers", type=int, default=0)
        g.add_argument("--ebdr_factor", type=int, default=2, help="EBDR mix grid factor (affects distillation + replay aug).")
        g.add_argument("--ebdr_num_crop", type=int, default=5, help="EBDR multi-crop count during distillation.")
        g.add_argument("--ebdr_mipc", type=int, default=600, help="EBDR candidates-per-class (mipc) during distillation.")
        g.add_argument("--ebdr_input_size", type=int, default=32, help="Input size used by EBDR (e.g., 32 for CIFAR).")
        g.add_argument("--ebdr_max_scale_crops", type=float, default=1.0, help="Max scale for EBDR replay RandomResizedCrop.")
        g.add_argument("--ebdr_arch_name", type=str, default=None, help="(Legacy) Teacher arch for EBDR distillation (e.g., resnet18_modified).")
        g.add_argument("--teacher_ckpt", type=str, default=None)
        g.add_argument("--ebdr_identity", action="store_true")
        g.add_argument("--ebdr_debug", action="store_true")
        g.add_argument("--ebdr_amp", type=int, choices=(0, 1), default=0,
                       help="Use BF16 autocast for EBDR model forwards on supported CUDA devices.")

        g.add_argument("--ebdr_store_raw_replay", type=int, default=0, help="If 1, also store raw stream samples in the (unprotected) buffer.")
        g.add_argument("--ebdr_tinyimg_map_k", type=int, default=32, help="TinyImageNet: samples/class to infer current->EBDR label mapping from teacher.")
        g.add_argument(
            "--ebdr_buffer_augment",
            type=str,
            default="ricap_patchmix",
            choices=["none", "patchmix", "ricap", "ricap_patchmix", "soft_cutmix"],
        )
        g.add_argument("--ebdr_replay_ce_weight", type=float, default=0.8)
        g.add_argument("--ebdr_der_weight", type=float, default=0.3)
        g.add_argument("--ebdr_ricap_beta", type=float, default=0.3)
        g.add_argument("--ebdr_patchmix_beta", type=float, default=0.5)
        g.add_argument("--ebdr_patchmix_grid", type=int, default=2)
        g.add_argument("--ebdr_patchmix_prob", type=float, default=0.5)
        g.add_argument("--ebdr_balance_steps", type=int, default=0)
        g.add_argument("--ebdr_balance_lr_scale", type=float, default=0.1)
        g.add_argument("--ebdr_xder_gamma", type=float, default=0.85)
        g.add_argument("--ebdr_future_constraint", type=int, default=1)
        g.add_argument("--ebdr_past_constraint", type=int, default=0)
        g.add_argument("--ebdr_constr_eta", type=float, default=0.1)
        g.add_argument("--ebdr_constr_margin", type=float, default=0.3)

        # CIFAR-10 raw-selected route only: optional LODE-DER++ training.
        # These names are EBDR-prefixed to avoid colliding with arguments of
        # standalone DER++/LODE model implementations in Mammoth.
        g.add_argument(
            "--ebdr_c10_use_lode_derpp",
            type=int,
            default=0,
            help=(
                "Enable LODE-DER++ losses only for seq-CIFAR10 with "
                "ebdr_store_raw_selected=1 and ebdr_store_raw_replay=0."
            ),
        )
        g.add_argument("--ebdr_c10_lode_alpha", type=float, default=0.2)
        g.add_argument("--ebdr_c10_lode_beta", type=float, default=0.5)
        g.add_argument("--ebdr_c10_lode_rho", type=float, default=0.05)
        g.add_argument("--ebdr_c10_lode_c", type=float, default=1.0)
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super().__init__(backbone, loss, args, transform, dataset=dataset)
        assert isinstance(self.buffer, Buffer)

        if not isinstance(self.net, _EBDRLogitBiasWrapper):
            self.net = _EBDRLogitBiasWrapper(self.net).to(getattr(self, "device", "cpu"))

        self._can_concat_forward = not any(
            isinstance(module, nn.modules.batchnorm._BatchNorm) for module in self.net.modules()
        )
        device = self._get_device()
        self._ebdr_amp_enabled = False
        if int(getattr(args, "ebdr_amp", 0)) and device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(device):
                self._ebdr_amp_enabled = torch.cuda.is_bf16_supported()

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
        self._ebdr_target_mode = str(getattr(args, "ebdr_target_mode", "composite"))

        legacy_seen = float(getattr(args, "ebdr_seen_ce_weight", 0.0))
        self._current_seen_ce_weight = float(getattr(args, "ebdr_current_seen_ce_weight", legacy_seen))
        self._replay_seen_ce_weight = float(getattr(args, "ebdr_replay_seen_ce_weight", legacy_seen))

        self._paper_loss_weight = float(getattr(args, "ebdr_paper_loss_weight", 0.0))
        self._paper_loss_temp = float(getattr(args, "ebdr_paper_loss_temp", 2.0))
        self._paper_loss_past_only = bool(int(getattr(args, "ebdr_paper_loss_past_only", 0)))
        
        self._ebdr_adaptive_quota = bool(int(getattr(args, "ebdr_adaptive_quota", 0)))
        self._ebdr_protected_budget = int(getattr(args, "ebdr_protected_budget", 0))
        self._ebdr_store_raw_selected = bool(int(getattr(args, "ebdr_store_raw_selected", 0)))

        self._ebdr_per_class = int(args.ebdr_per_class)
        self._ebdr_identity = bool(getattr(args, "ebdr_identity", False))
        self._ebdr_debug = bool(getattr(args, "ebdr_debug", False))

        self._store_raw_replay = bool(int(getattr(args, "ebdr_store_raw_replay", 0)))

        self._ebdr_factor = int(getattr(args, "ebdr_factor", 2))
        self._ebdr_input_size = int(getattr(args, "ebdr_input_size", 32))
        self._ebdr_max_scale_crops = float(getattr(args, "ebdr_max_scale_crops", 1.0))
        self._tinyimg_cur_to_ebdr: Optional[torch.Tensor] = None
        self._tinyimg_ebdr_to_cur: Optional[torch.Tensor] = None
        self._tinyimg_map_k = int(getattr(args, "ebdr_tinyimg_map_k", 32))
        self._buffer_augment = str(getattr(args, "ebdr_buffer_augment", "ricap_patchmix"))
        self._replay_ce_weight = float(getattr(args, "ebdr_replay_ce_weight", 2.0))
        self._der_weight = float(getattr(args, "ebdr_der_weight", 1.0))
        self._ricap_beta = float(getattr(args, "ebdr_ricap_beta", 0.3))
        self._patchmix_beta = float(getattr(args, "ebdr_patchmix_beta", 0.5))
        self._patchmix_grid = max(1, int(getattr(args, "ebdr_patchmix_grid", 2)))
        self._patchmix_prob = min(1.0, max(0.0, float(getattr(args, "ebdr_patchmix_prob", 0.5))))

        self._balance_steps = int(getattr(args, "ebdr_balance_steps", 120))
        self._balance_lr_scale = float(getattr(args, "ebdr_balance_lr_scale", 0.1))
        self._xder_gamma = float(getattr(args, "ebdr_xder_gamma", 0.85))
        self._future_constraint = bool(int(getattr(args, "ebdr_future_constraint", 1)))
        self._past_constraint = bool(int(getattr(args, "ebdr_past_constraint", 0)))
        self._constr_eta = float(getattr(args, "ebdr_constr_eta", 0.1))
        self._constr_margin = float(getattr(args, "ebdr_constr_margin", 0.3))

        # Explicit opt-in. Even when enabled, the helper below also checks the
        # dataset and storage route, so CIFAR-100, TinyImageNet, ImageNet-R,
        # composites, and every other settled path remain unchanged.
        self._c10_use_lode_derpp = bool(
            int(getattr(args, "ebdr_c10_use_lode_derpp", 0))
        )
        self._c10_lode_alpha = float(
            getattr(args, "ebdr_c10_lode_alpha", 0.2)
        )
        self._c10_lode_beta = float(
            getattr(args, "ebdr_c10_lode_beta", 0.5)
        )
        self._c10_lode_rho = float(
            getattr(args, "ebdr_c10_lode_rho", 0.05)
        )
        self._c10_lode_c = float(
            getattr(args, "ebdr_c10_lode_c", 1.0)
        )
        # CIFAR-10 LODE persistent reservoir metadata. These fields are used
        # only by _use_cifar10_lode_derpp(); all other dataset/routes ignore them.
        # _c10_lode_online_seen is the sequence-wide number of stream examples
        # processed by the reservoir sampler. It is intentionally NOT reset at
        # later task boundaries.
        self._c10_lode_online_seen = 0
        self._c10_lode_reservoir_filled = 0
        self._c10_lode_partition_ready = False
        self._c10_lode_online_full_announced = False

        # CIFAR-10 LODE only: per-class stream counts and occupied suffix slots.
        # These make the persistent reservoir class-balanced while preserving
        # standard reservoir replacement independently inside each class.
        self._c10_lode_class_seen: Dict[int, int] = {}
        self._c10_lode_reservoir_slots: Dict[int, List[int]] = {}

        self.update_counter = torch.zeros(int(getattr(self.args, "buffer_size", 0) or 0), device=self.buffer.device)
        self._teacher_dataset = str(getattr(args, "ebdr_teacher_dataset", "cifar100"))
        self._teacher_arch = getattr(args, "ebdr_teacher_arch", None)

        # Diagnostics only. These values never enter the training objective.
        self._c10_dbg_epoch_key = None
        self._c10_dbg_epoch_stats: Dict[str, List[float]] = {}

        if self._c10_debug_enabled():
            print(
                "[CIFAR10-DIAG-CONFIG]",
                f"minibatch={int(getattr(args, 'minibatch_size', 128))}",
                f"replay_past_ce={self._replay_ce_weight}",
                f"current_seen_ce={self._current_seen_ce_weight}",
                f"replay_seen_ce={self._replay_seen_ce_weight}",
                f"paper_kl={self._paper_loss_weight}",
                f"der={self._der_weight}",
                f"balance_steps={self._balance_steps}",
                f"balance_lr_scale={self._balance_lr_scale}",
                f"future_constraint={int(self._future_constraint)}",
                f"past_constraint={int(self._past_constraint)}",
                f"lode_derpp={int(self._use_cifar10_lode_derpp())}",
                f"lode_alpha={self._c10_lode_alpha}",
                f"lode_beta={self._c10_lode_beta}",
                f"lode_rho={self._c10_lode_rho}",
                f"lode_C={self._c10_lode_c}",
                f"lode_balanced_reservoir={int(self._use_cifar10_lode_derpp())}",
                f"lode_ebdr_kl_active={int(self._use_cifar10_lode_derpp() and self._paper_loss_weight != 0.0)}",
                f"lode_boundary_mix={int(self._use_cifar10_lode_derpp())}",
                flush=True,
            )
        
        if getattr(self.dataset, "NAME", "").startswith("seq-tinyimg"):
            n_classes = int(getattr(self.dataset, "N_CLASSES", 200) or 200)
            self._tinyimg_cur_to_ebdr = torch.full((n_classes,), -1, dtype=torch.long)
            self._tinyimg_ebdr_to_cur = torch.full((200,), -1, dtype=torch.long)
            if self._teacher_dataset == "cifar100":
                self._teacher_dataset = "tinyimagenet"
                args.ebdr_teacher_dataset = "tinyimagenet"
            if self._teacher_arch is None:
                self._teacher_arch = "resnet18_modified"
                args.ebdr_teacher_arch = "resnet18_modified"
            if self._ebdr_input_size == 32:
                self._ebdr_input_size = 64
                args.ebdr_input_size = 64
        self._ebdr_replay_transform = self._build_ebdr_replay_transform()

        cfg: Dict[str, Any] = dict(
            iters=int(args.ebdr_iters),
            lr=float(args.ebdr_lr),
            augment=bool(args.ebdr_augment),
            seed=int(args.ebdr_seed),
            gather_bs=int(args.ebdr_gather_bs),
            gather_workers=int(args.ebdr_gather_workers),
            factor=int(getattr(args, "ebdr_factor", 2)),
            num_crop=int(getattr(args, "ebdr_num_crop", 5)),
            mipc=int(getattr(args, "ebdr_mipc", 600)),
            input_size=int(getattr(args, "ebdr_input_size", 32)),
            identity=bool(getattr(args, "ebdr_identity", False)),
            debug=bool(getattr(args, "ebdr_debug", False)),
            dataset_name=str(getattr(args, "ebdr_teacher_dataset", "cifar100")),
            return_raw_selected=bool(getattr(args, "ebdr_store_raw_selected", 0)),

            # Official EBDR interaction-energy selector.
            interaction_energy=bool(int(getattr(args, "ebdr_interaction_energy", 0))),
            interaction_lambda=float(getattr(args, "ebdr_interaction_lambda", 0.05)),
            interaction_pool_mult=float(getattr(args, "ebdr_interaction_pool_mult", 2.0)),
            interaction_temp=float(getattr(args, "ebdr_interaction_temp", 2.0)),
            interaction_steps=int(getattr(args, "ebdr_interaction_steps", 5)),
        )

        distill_teacher_arch = getattr(args, "ebdr_arch_name", None) or getattr(args, "ebdr_teacher_arch", None)
        if distill_teacher_arch:
            cfg["teacher_arch"] = str(distill_teacher_arch)
        teacher_ckpt = getattr(args, "teacher_ckpt", None)
        if teacher_ckpt:
            cfg["teacher_ckpt"] = teacher_ckpt
        if getattr(args, "ebdr_gather_limit", None) is not None:
            cfg["gather_limit"] = int(args.ebdr_gather_limit)

        self._ebdr = EBDRDistiller(
            cfg=cfg,
            ebdr_root=args.ebdr_root,
            main_py_rel=args.ebdr_bridge_rel,
            backend=None,
        )

        if int(getattr(args, "ebdr_use_slow_learner", 0)):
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
                    raise RuntimeError(f"TinyImageNet label {yi} has no EBDR mapping.")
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
        Fill current-label -> EBDR-label mapping for TinyImageNet.

        Mammoth TinyImageNet class ids and EBDR TinyImageNet class ids may not use
        the same ordering. This function uses the static mapping table already
        defined at the top of the file:
            _TINYIMG_MAMMOTH_TO_EBDR
            _TINYIMG_EBDR_TO_MAMMOTH
        """
        if self._tinyimg_cur_to_ebdr is None or self._tinyimg_ebdr_to_cur is None:
            return

        target_labels = [int(c) for c in target_labels]
        if not target_labels:
            return

        n_cur = int(self._tinyimg_cur_to_ebdr.numel())
        n_ebdr = int(self._tinyimg_ebdr_to_cur.numel())

        for c in target_labels:
            if c < 0 or c >= n_cur:
                continue

            ebdr_id = int(_TINYIMG_MAMMOTH_TO_EBDR[c])

            if ebdr_id < 0 or ebdr_id >= n_ebdr:
                raise RuntimeError(
                    f"TinyImageNet mapping invalid: current label {c} maps to EBDR label {ebdr_id}."
                )

            self._tinyimg_cur_to_ebdr[c] = int(ebdr_id)
            self._tinyimg_ebdr_to_cur[ebdr_id] = int(c)

        if getattr(self, "_ebdr_debug", False):
            mapped = int((self._tinyimg_cur_to_ebdr >= 0).sum().item())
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

    def _dataset_targets(self, dataset) -> Optional[torch.Tensor]:
        if isinstance(dataset, self._XYDataset):
            return self._dataset_targets(dataset.base)
        if isinstance(dataset, self._LabelOffsetDataset):
            targets = self._dataset_targets(dataset.base)
            return targets + dataset.offset if targets is not None else None
        if isinstance(dataset, self._LabelMapDataset):
            targets = self._dataset_targets(dataset.base)
            if targets is None:
                return None
            valid = (targets >= 0) & (targets < dataset.label_map.numel())
            mapped = dataset.label_map[targets[valid]]
            if bool((mapped < 0).any()):
                return None
            targets = targets.clone()
            targets[valid] = mapped
            return targets

        dataset = _unwrap_mammoth_dataset(dataset)
        if getattr(dataset, "target_transform", None) is not None:
            return None
        targets = getattr(dataset, "targets", None)
        if isinstance(targets, (np.ndarray, list, torch.Tensor)):
            targets = torch.as_tensor(targets, dtype=torch.long, device="cpu")
            if targets.ndim == 1 and targets.numel() == len(dataset):
                return targets
        return None

    def _seen_classes(self, dataset, device):
        batch_size, scan_limit = 512, 50000
        targets = self._dataset_targets(dataset)
        if targets is not None:
            # Match the fallback scan, including the full final batch.
            scan_count = ((scan_limit + batch_size - 1) // batch_size) * batch_size
            return torch.unique(targets[:scan_count], sorted=True).tolist()

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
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
                if sum(t.numel() for t in ys) >= scan_limit:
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

    def _build_ebdr_replay_transform(self) -> tv_transforms.Compose:
        factor = max(1, int(self._ebdr_factor))
        scale_min = 1.0 / float(factor)
        scale_max = float(self._ebdr_max_scale_crops)
        if scale_max < scale_min:
            scale_max = scale_min

        augment = [
            ShufflePatches(factor),
            tv_transforms.RandomResizedCrop(
                size=self._ebdr_input_size,
                scale=(scale_min, scale_max),
                antialias=True,
            ),
            tv_transforms.RandomHorizontalFlip(),
        ]

        mean, std = self._infer_dataset_norm_stats()
        if mean is not None and std is not None:
            augment.append(tv_transforms.Normalize(mean, std))

        return tv_transforms.Compose(augment)

    def _c10_lode_partition_layout(self):
        """Return (EBDR budget, reservoir start, reservoir capacity).

        Active only on seq-CIFAR10 raw-selected LODE-DER++. For buffer_size=500:
            indices [0, 250)   -> protected EBDR
            indices [250, 500) -> persistent class-balanced reservoir
        """
        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        ebdr_budget = max(1, capacity // 2)
        reservoir_start = ebdr_budget
        reservoir_capacity = max(0, capacity - ebdr_budget)
        return ebdr_budget, reservoir_start, reservoir_capacity

    def _c10_lode_reservoir_target_counts(self) -> Dict[int, int]:
        """Balanced suffix quota for every class visible in the current task."""
        _, _, reservoir_capacity = self._c10_lode_partition_layout()
        seen_end = (int(getattr(self, "current_task", 0)) + 1) * max(1, int(self.cpt))
        n_classes = int(getattr(self.dataset, "N_CLASSES", seen_end) or seen_end)
        seen_end = min(seen_end, n_classes)
        return self._adaptive_target_counts(list(range(seen_end)), reservoir_capacity)

    def _rebuild_c10_lode_reservoir_slot_map(self) -> None:
        """Recreate class -> absolute suffix-index metadata."""
        self._c10_lode_reservoir_slots = {}
        if not bool(getattr(self, "_c10_lode_partition_ready", False)):
            return
        if not hasattr(self.buffer, "labels"):
            return

        _, reservoir_start, reservoir_capacity = self._c10_lode_partition_layout()
        filled = min(
            int(getattr(self, "_c10_lode_reservoir_filled", 0)),
            reservoir_capacity,
        )
        if filled <= 0:
            return

        labels = self.buffer.labels[
            reservoir_start:reservoir_start + filled
        ].detach().long().cpu().tolist()
        for offset, label in enumerate(labels):
            self._c10_lode_reservoir_slots.setdefault(int(label), []).append(
                reservoir_start + int(offset)
            )

    def _rebalance_c10_lode_reservoir_for_seen_classes(self) -> None:
        """Shrink old class reservoirs to the new balanced quotas at task start."""
        if not self._use_cifar10_lode_derpp():
            return
        if not bool(getattr(self, "_c10_lode_partition_ready", False)):
            return
        if not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "labels"):
            return

        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        ebdr_budget, reservoir_start, reservoir_capacity = self._c10_lode_partition_layout()
        old_filled = min(
            int(getattr(self, "_c10_lode_reservoir_filled", 0)),
            reservoir_capacity,
        )
        targets = self._c10_lode_reservoir_target_counts()

        selected_abs = []
        if old_filled > 0:
            suffix_labels = self.buffer.labels[
                reservoir_start:reservoir_start + old_filled
            ].detach().long()
            for cls in sorted(targets):
                quota = int(targets[cls])
                if quota <= 0:
                    continue
                rel = torch.nonzero(
                    suffix_labels == int(cls),
                    as_tuple=False,
                ).view(-1)
                if rel.numel() == 0:
                    continue
                take = min(quota, int(rel.numel()))
                chosen = rel[
                    torch.randperm(rel.numel(), device=rel.device)[:take]
                ] + reservoir_start
                selected_abs.append(chosen)

        if selected_abs:
            selected_abs = torch.cat(selected_abs, dim=0).long()
            selected_abs = selected_abs[
                torch.randperm(selected_abs.numel(), device=selected_abs.device)
            ][:reservoir_capacity]
            new_filled = int(selected_abs.numel())

            for attr_name in ("examples", "labels", "logits", "task_labels", "true_labels"):
                if not hasattr(self.buffer, attr_name):
                    continue
                tensor = getattr(self.buffer, attr_name)
                chosen = tensor.index_select(
                    0,
                    selected_abs.to(tensor.device),
                ).detach().clone()
                tensor[
                    reservoir_start:reservoir_start + new_filled
                ] = chosen.to(tensor.device)
        else:
            new_filled = 0

        self._c10_lode_reservoir_filled = new_filled
        self.buffer.set_protected_size(ebdr_budget)
        self.buffer.num_seen_examples = min(
            capacity,
            int(getattr(self.buffer, "_protected_filled", 0)) + new_filled,
        )
        self._rebuild_c10_lode_reservoir_slot_map()

        if self._ebdr_debug:
            counts = {
                int(cls): len(slots)
                for cls, slots in sorted(self._c10_lode_reservoir_slots.items())
            }
            print(
                "[CIFAR10-LODE-RESERVOIR-REBALANCE]",
                f"task={int(getattr(self, 'current_task', 0))}",
                f"filled={new_filled}/{reservoir_capacity}",
                f"targets={targets}",
                f"counts={counts}",
                flush=True,
            )

    def _stage_c10_lode_task1_reservoir_suffix(self) -> None:
        """Create an exactly class-balanced persistent suffix after Task 1."""
        if not self._use_cifar10_lode_derpp():
            return
        if int(getattr(self, "current_task", 0)) != 0:
            return
        if bool(getattr(self, "_c10_lode_partition_ready", False)):
            return
        if not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "labels"):
            return

        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        ebdr_budget, reservoir_start, reservoir_capacity = self._c10_lode_partition_layout()
        source_filled = min(
            int(getattr(self, "_c10_lode_reservoir_filled", 0)),
            capacity,
        )
        if source_filled <= 0 or reservoir_capacity <= 0:
            self._c10_lode_reservoir_filled = 0
            return

        source_labels = self.buffer.labels[:source_filled].detach().long()
        seen_end = (int(getattr(self, "current_task", 0)) + 1) * max(1, int(self.cpt))
        targets = self._adaptive_target_counts(
            list(range(seen_end)),
            reservoir_capacity,
        )

        selected_parts = []
        selected_mask = torch.zeros(
            source_filled,
            dtype=torch.bool,
            device=source_labels.device,
        )
        for cls in sorted(targets):
            quota = int(targets[cls])
            rel = torch.nonzero(source_labels == int(cls), as_tuple=False).view(-1)
            if quota <= 0 or rel.numel() == 0:
                continue
            take = min(quota, int(rel.numel()))
            chosen = rel[
                torch.randperm(rel.numel(), device=rel.device)[:take]
            ]
            selected_parts.append(chosen)
            selected_mask[chosen] = True

        selected = (
            torch.cat(selected_parts, dim=0)
            if selected_parts
            else torch.empty(0, dtype=torch.long, device=source_labels.device)
        )

        missing = reservoir_capacity - int(selected.numel())
        if missing > 0:
            remaining = torch.nonzero(~selected_mask, as_tuple=False).view(-1)
            if remaining.numel() > 0:
                extra = remaining[
                    torch.randperm(remaining.numel(), device=remaining.device)[
                        :min(missing, int(remaining.numel()))
                    ]
                ]
                selected = torch.cat((selected, extra), dim=0)

        keep_n = min(int(selected.numel()), reservoir_capacity)
        selected = selected[:keep_n]
        selected = selected[
            torch.randperm(selected.numel(), device=selected.device)
        ]
        dst = slice(reservoir_start, reservoir_start + keep_n)

        for attr_name in ("examples", "labels", "logits", "task_labels", "true_labels"):
            if not hasattr(self.buffer, attr_name):
                continue
            tensor = getattr(self.buffer, attr_name)
            chosen = tensor.index_select(
                0,
                selected.to(tensor.device),
            ).detach().clone()
            tensor[dst] = chosen.to(tensor.device)

        self._c10_lode_reservoir_filled = keep_n
        self.buffer.set_protected_size(ebdr_budget)
        self.buffer._protected_filled = 0
        self._c10_lode_partition_ready = True
        self.buffer.num_seen_examples = reservoir_start + keep_n
        self._rebuild_c10_lode_reservoir_slot_map()

        if self._ebdr_debug:
            counts = {
                int(cls): len(slots)
                for cls, slots in sorted(self._c10_lode_reservoir_slots.items())
            }
            print(
                "[CIFAR10-LODE-STAGE-PERSISTENT]",
                f"task=0 ebdr_budget={ebdr_budget}",
                f"reservoir={keep_n}/{reservoir_capacity}",
                f"targets={targets}",
                f"counts={counts}",
                flush=True,
            )

    def _finalize_c10_lode_persistent_partition(self) -> None:
        """Finalize metadata after rebuilding only the protected EBDR prefix."""
        if not self._use_cifar10_lode_derpp():
            return

        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        ebdr_budget, _, reservoir_capacity = self._c10_lode_partition_layout()
        protected_filled = min(
            int(getattr(self.buffer, "_protected_filled", 0)),
            ebdr_budget,
        )
        reservoir_filled = min(
            int(getattr(self, "_c10_lode_reservoir_filled", 0)),
            reservoir_capacity,
        )

        self.buffer.set_protected_size(ebdr_budget)
        self.buffer._protected_filled = protected_filled
        self._c10_lode_reservoir_filled = reservoir_filled
        self._c10_lode_partition_ready = True
        self.buffer.num_seen_examples = min(
            capacity,
            protected_filled + reservoir_filled,
        )
        self._rebuild_c10_lode_reservoir_slot_map()

        if self._ebdr_debug:
            reservoir_counts = {
                int(cls): len(slots)
                for cls, slots in sorted(self._c10_lode_reservoir_slots.items())
            }
            print(
                "[CIFAR10-LODE-PERSISTENT-SPLIT]",
                f"task={int(getattr(self, 'current_task', 0))}",
                f"ebdr={protected_filled}/{ebdr_budget}",
                f"reservoir={reservoir_filled}/{reservoir_capacity}",
                f"reservoir_counts={reservoir_counts}",
                f"buffer_len={len(self.buffer)}",
                flush=True,
            )

    def _prepare_c10_lode_online_buffer(self) -> None:
        """Prepare the CIFAR-10-only EBDR + balanced persistent reservoir."""
        if not self._use_cifar10_lode_derpp():
            return

        task_id = int(getattr(self, "current_task", 0))
        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        ebdr_budget, _, reservoir_capacity = self._c10_lode_partition_layout()
        self._c10_lode_online_full_announced = False

        if task_id == 0 and not bool(getattr(self, "_c10_lode_partition_ready", False)):
            self.buffer.empty()
            self.buffer.set_protected_size(0)
            self.buffer._protected_filled = 0
            self._c10_lode_online_seen = 0
            self._c10_lode_reservoir_filled = 0
            self._c10_lode_class_seen = {}
            self._c10_lode_reservoir_slots = {}
            protected_filled = 0
            writable_capacity = capacity
        else:
            self.buffer.set_protected_size(ebdr_budget)
            protected_filled = min(
                int(getattr(self.buffer, "_protected_filled", 0)),
                ebdr_budget,
            )
            self.buffer._protected_filled = protected_filled
            self._c10_lode_reservoir_filled = min(
                int(getattr(self, "_c10_lode_reservoir_filled", 0)),
                reservoir_capacity,
            )
            self._c10_lode_partition_ready = True

            # Reduce old classes to the current balanced quota. New classes
            # fill the released slots online during this task.
            self._rebalance_c10_lode_reservoir_for_seen_classes()
            protected_filled = min(
                int(getattr(self.buffer, "_protected_filled", 0)),
                ebdr_budget,
            )
            writable_capacity = reservoir_capacity

        if self._ebdr_debug:
            print(
                "[CIFAR10-LODE-BUFFER-PREP]",
                f"task={task_id}",
                f"protected={protected_filled}",
                f"online_capacity={writable_capacity}",
                f"reservoir_filled={int(self._c10_lode_reservoir_filled)}",
                f"balanced={int(bool(getattr(self, '_c10_lode_partition_ready', False)))}",
                f"buffer_len={len(self.buffer)}",
                flush=True,
            )

    def _add_c10_lode_online_samples(
        self,
        examples: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        """Update the CIFAR-10-only persistent class-balanced reservoir."""
        if not self._use_cifar10_lode_derpp() or examples is None or examples.numel() == 0:
            return

        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))
        partition_ready = bool(getattr(self, "_c10_lode_partition_ready", False))
        if partition_ready:
            _, start, online_capacity = self._c10_lode_partition_layout()
            target_counts = self._c10_lode_reservoir_target_counts()
            if not self._c10_lode_reservoir_slots:
                self._rebuild_c10_lode_reservoir_slot_map()
        else:
            start = 0
            online_capacity = capacity
            target_counts = {}

        if online_capacity <= 0:
            return

        examples = examples.detach().to(self.buffer.device)
        labels = labels.detach().long().to(self.buffer.device)
        logits = logits.detach().to(self.buffer.device)
        task_labels = torch.full(
            (examples.size(0),),
            int(getattr(self, "current_task", 0)),
            dtype=torch.long,
            device=self.buffer.device,
        )

        if not hasattr(self.buffer, "examples"):
            self.buffer.init_tensors(examples, labels, logits, task_labels, None)

        for i in range(examples.size(0)):
            cls = int(labels[i].item())
            old_seen_cls = int(self._c10_lode_class_seen.get(cls, 0))
            new_seen_cls = old_seen_cls + 1
            self._c10_lode_class_seen[cls] = new_seen_cls

            if not partition_ready:
                seen = int(self._c10_lode_online_seen)
                if seen < online_capacity:
                    slot = seen
                else:
                    candidate = int(np.random.randint(0, seen + 1))
                    if candidate >= online_capacity:
                        self._c10_lode_online_seen += 1
                        continue
                    slot = candidate
                index = start + slot
            else:
                quota = int(target_counts.get(cls, 0))
                if quota <= 0:
                    self._c10_lode_online_seen += 1
                    continue

                class_slots = self._c10_lode_reservoir_slots.setdefault(cls, [])
                if len(class_slots) < quota:
                    if self._c10_lode_reservoir_filled >= online_capacity:
                        self._c10_lode_online_seen += 1
                        continue
                    index = start + int(self._c10_lode_reservoir_filled)
                    self._c10_lode_reservoir_filled += 1
                    class_slots.append(index)
                else:
                    candidate = int(np.random.randint(0, new_seen_cls))
                    if candidate >= quota:
                        self._c10_lode_online_seen += 1
                        continue
                    index = int(class_slots[candidate])

            self.buffer.examples[index] = examples[i]
            self.buffer.labels[index] = labels[i]
            self.buffer.logits[index] = logits[i]
            self.buffer.task_labels[index] = task_labels[i]
            self._c10_lode_online_seen += 1

        if not partition_ready:
            self._c10_lode_reservoir_filled = min(
                int(self._c10_lode_online_seen),
                online_capacity,
            )

        physically_filled = start + int(self._c10_lode_reservoir_filled)
        self.buffer.num_seen_examples = min(capacity, physically_filled)

        if (
            self._ebdr_debug
            and self._c10_lode_reservoir_filled >= online_capacity
            and not bool(getattr(self, "_c10_lode_online_full_announced", False))
        ):
            self._c10_lode_online_full_announced = True
            counts = (
                {
                    int(cls): len(slots)
                    for cls, slots in sorted(self._c10_lode_reservoir_slots.items())
                }
                if partition_ready
                else {}
            )
            print(
                "[CIFAR10-LODE-ONLINE-FULL]",
                f"task={int(getattr(self, 'current_task', 0))}",
                f"protected={start}",
                f"reservoir={int(self._c10_lode_reservoir_filled)}",
                f"class_counts={counts}",
                f"total={self.buffer.num_seen_examples}",
                flush=True,
            )

    def begin_task(self, dataset):
        if getattr(self, "_ebdr_debug", False):
            print(f"[DBG] ErEBDR.begin_task called: current_task={getattr(self, 'current_task', None)}")

        try:
            super().begin_task(dataset)
        except Exception:
            pass

        train_loader = getattr(dataset, "train_loader", None)
        _set_raw_dataset_skip_not_aug(
            getattr(train_loader, "dataset", None),
            not self._store_raw_replay and not self._use_cifar10_lode_derpp(),
        )

        # CIFAR-10 LODE gets a protected-old / writable-current split.
        # All other routes are untouched.
        if self._use_cifar10_lode_derpp():
            self._prepare_c10_lode_online_buffer()

        if self._tinyimg_cur_to_ebdr is None:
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

        if getattr(self, "_ebdr_debug", False):
            cur_to_ebdr = self._tinyimg_cur_to_ebdr
            print(f"[DBG BEGIN_TASK_MAP] mapped_n={int((cur_to_ebdr>=0).sum())} "
                f"cur_labels_minmax={(min(cur_labels), max(cur_labels)) if cur_labels else None}")

    def _amp_context(self, device):
        if self._ebdr_amp_enabled and torch.device(device).type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _forward_unbiased(self, inputs: torch.Tensor) -> torch.Tensor:
        if isinstance(self.net, _EBDRLogitBiasWrapper):
            return self.net.forward_unbiased(inputs)
        return self.net(inputs)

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

    def _is_cifar10_raw_selected_route(self) -> bool:
        """True only for seq-CIFAR10 + raw-selected EBDR + protected replay."""
        ds_name = str(
            getattr(getattr(self, "dataset", None), "NAME", "")
            or getattr(self.args, "dataset", "")
            or ""
        ).lower().replace("_", "-")
        return (
            ds_name in ("seq-cifar10", "cifar10")
            and bool(getattr(self, "_ebdr_store_raw_selected", False))
            and not bool(getattr(self, "_store_raw_replay", False))
        )

    def _use_cifar10_lode_derpp(self) -> bool:
        """
        Enable LODE-DER++ only for the isolated CIFAR-10 raw-selected path.

        The explicit flag makes this experiment reversible, while the route
        check guarantees that all other datasets and EBDR modes execute the
        pre-existing implementation byte-for-byte through _observe_existing().
        """
        return (
            bool(getattr(self, "_c10_use_lode_derpp", False))
            and self._is_cifar10_raw_selected_route()
        )

    def _c10_debug_enabled(self) -> bool:
        return bool(getattr(self, "_ebdr_debug", False)) and self._is_cifar10_raw_selected_route()

    def _c10_dbg_add(self, name: str, value: float, weight: int = 1) -> None:
        if not np.isfinite(float(value)) or int(weight) <= 0:
            return
        slot = self._c10_dbg_epoch_stats.setdefault(name, [0.0, 0.0])
        slot[0] += float(value) * int(weight)
        slot[1] += int(weight)

    def _c10_dbg_flush_epoch(self) -> None:
        if not self._c10_debug_enabled() or self._c10_dbg_epoch_key is None:
            return
        if not self._c10_dbg_epoch_stats:
            return

        task_id, epoch_id = self._c10_dbg_epoch_key
        parts = []
        ordered = (
            "current_local_ce", "current_seen_ce", "current_local_acc", "current_seen_acc",
            "current_minus_old_margin", "current_old_win_pct",
            "replay_seen_ce", "replay_seen_acc", "replay_past_ce", "paper_kl_taskaware",
            "replay_correct_minus_new_margin", "replay_new_win_pct",
        )
        for name in ordered:
            total, count = self._c10_dbg_epoch_stats.get(name, (0.0, 0.0))
            if count > 0:
                parts.append(f"{name}={total / count:.4f}")

        print(
            "[CIFAR10-EPOCH-DIAG]",
            f"task={task_id}",
            f"epoch={epoch_id}",
            *parts,
            flush=True,
        )
        self._c10_dbg_epoch_stats = {}

    @torch.no_grad()
    def _c10_dbg_record_batch(
        self,
        epoch,
        logits: torch.Tensor,
        labels: torch.Tensor,
        start: int,
        end: int,
        buf_outputs: Optional[torch.Tensor],
        buf_labels: Optional[torch.Tensor],
        buf_logits: Optional[torch.Tensor],
    ) -> None:
        if not self._c10_debug_enabled():
            return

        epoch_id = int(epoch) if epoch is not None else -1
        key = (int(getattr(self, "current_task", 0)), epoch_id)
        if self._c10_dbg_epoch_key is None:
            self._c10_dbg_epoch_key = key
        elif self._c10_dbg_epoch_key != key:
            self._c10_dbg_flush_epoch()
            self._c10_dbg_epoch_key = key

        n_cur = int(labels.numel())
        if n_cur > 0 and end > start:
            local = labels.long() - int(start)
            valid = (local >= 0) & (local < (end - start))
            if bool(valid.any()):
                cur_local_logits = logits[valid, start:end]
                cur_local_labels = local[valid]
                self._c10_dbg_add(
                    "current_local_ce",
                    F.cross_entropy(cur_local_logits, cur_local_labels).item(),
                    int(valid.sum().item()),
                )
                self._c10_dbg_add(
                    "current_local_acc",
                    (cur_local_logits.argmax(1) == cur_local_labels).float().mean().item(),
                    int(valid.sum().item()),
                )

            seen_mask = (labels >= 0) & (labels < end)
            if bool(seen_mask.any()):
                cur_seen_logits = logits[seen_mask, :end]
                cur_seen_labels = labels[seen_mask]
                self._c10_dbg_add(
                    "current_seen_ce",
                    F.cross_entropy(cur_seen_logits, cur_seen_labels).item(),
                    int(seen_mask.sum().item()),
                )
                self._c10_dbg_add(
                    "current_seen_acc",
                    (cur_seen_logits.argmax(1) == cur_seen_labels).float().mean().item(),
                    int(seen_mask.sum().item()),
                )

            if start > 0:
                new_best = logits[:, start:end].max(1).values
                old_best = logits[:, :start].max(1).values
                margin = new_best - old_best
                self._c10_dbg_add("current_minus_old_margin", margin.mean().item(), n_cur)
                self._c10_dbg_add("current_old_win_pct", (margin < 0).float().mean().item(), n_cur)

        if buf_outputs is None or buf_labels is None or buf_outputs.numel() == 0:
            return

        seen_end = min(int(end), int(buf_outputs.size(1)))
        replay_mask = (buf_labels >= 0) & (buf_labels < seen_end)
        n_rep = int(replay_mask.sum().item())
        if n_rep > 0:
            rep_logits = buf_outputs[replay_mask, :seen_end]
            rep_labels = buf_labels[replay_mask]
            self._c10_dbg_add("replay_seen_ce", F.cross_entropy(rep_logits, rep_labels).item(), n_rep)
            self._c10_dbg_add(
                "replay_seen_acc",
                (rep_logits.argmax(1) == rep_labels).float().mean().item(),
                n_rep,
            )

        if start > 0:
            past_mask = (buf_labels >= 0) & (buf_labels < start)
            n_past = int(past_mask.sum().item())
            if n_past > 0:
                past_logits = buf_outputs[past_mask, :start]
                past_labels = buf_labels[past_mask]
                self._c10_dbg_add("replay_past_ce", F.cross_entropy(past_logits, past_labels).item(), n_past)

                if end > start:
                    rows = torch.arange(n_past, device=buf_outputs.device)
                    correct = buf_outputs[past_mask][rows, past_labels]
                    new_best = buf_outputs[past_mask, start:end].max(1).values
                    margin = correct - new_best
                    self._c10_dbg_add("replay_correct_minus_new_margin", margin.mean().item(), n_past)
                    self._c10_dbg_add("replay_new_win_pct", (margin < 0).float().mean().item(), n_past)

        if buf_logits is not None and buf_logits.shape == buf_outputs.shape:
            self._c10_dbg_add(
                "paper_kl_taskaware",
                self._c10_task_aware_paper_loss(
                    buf_outputs,
                    buf_logits,
                    buf_labels,
                ).item(),
                int(buf_labels.numel()),
            )

    @torch.no_grad()
    def _c10_debug_buffer(self, tag: str, device: torch.device) -> None:
        """Deterministic diagnostics on the complete protected buffer."""
        if not self._c10_debug_enabled() or self.buffer.is_empty():
            return

        filled = min(
            int(getattr(self.buffer, "_protected_filled", 0)),
            int(getattr(self.buffer, "protected_size", 0)),
            len(self.buffer),
        )
        if filled <= 0:
            return

        xs = self.buffer.examples[:filled].detach()
        ys = self.buffer.labels[:filled].detach().long()
        seen_end = int(getattr(self, "n_seen_classes", 0))
        if seen_end <= 0:
            return

        mean, std = self._infer_dataset_norm_stats()
        mean_t = std_t = None
        if mean is not None and std is not None:
            mean_t = torch.tensor(mean, device=device, dtype=xs.dtype).view(1, 3, 1, 1)
            std_t = torch.tensor(std, device=device, dtype=xs.dtype).view(1, 3, 1, 1)

        was_training = self.net.training
        self.net.eval()
        outs = []
        bs = int(getattr(self.args, "batch_size", 128) or 128)
        for st in range(0, filled, bs):
            xb = xs[st:st + bs].to(device, non_blocking=True)
            if mean_t is not None and std_t is not None:
                xb = (xb - mean_t) / std_t
            out = self._forward_unbiased(xb)
            if isinstance(out, (tuple, list)):
                out = out[0]
            outs.append(out[:, :seen_end].detach().cpu())
        self.net.train(was_training)

        logits = torch.cat(outs, dim=0)
        ys_cpu = ys.cpu()
        pred = logits.argmax(1)
        overall = (pred == ys_cpu).float().mean().item() * 100.0

        per_class = {}
        for c in sorted(int(v) for v in torch.unique(ys_cpu).tolist()):
            mask = ys_cpu == c
            per_class[c] = round((pred[mask] == ys_cpu[mask]).float().mean().item() * 100.0, 1)

        cpt = int(self.cpt)
        task_pred = logits.view(logits.size(0), -1, cpt).max(2).values.argmax(1)
        task_true = torch.div(ys_cpu, cpt, rounding_mode="floor")
        task_route = (task_pred == task_true).float().mean().item() * 100.0

        target_agree = None
        target_entropy = None
        if hasattr(self.buffer, "logits") and self.buffer.logits is not None and self.buffer.logits.numel() > 0:
            stored = self.buffer.logits[:filled, :seen_end].detach().cpu()
            if stored.shape == logits.shape:
                target_agree = (stored.argmax(1) == ys_cpu).float().mean().item() * 100.0
                probs = F.softmax(stored / max(float(self._paper_loss_temp), 1e-6), dim=1)
                target_entropy = (-(probs * probs.clamp_min(1e-12).log()).sum(1)).mean().item()

        print(
            "[CIFAR10-BUFFER-DIAG]",
            f"tag={tag}",
            f"task={int(getattr(self, 'current_task', 0))}",
            f"n={filled}",
            f"seen={seen_end}",
            f"class_acc={overall:.2f}",
            f"task_route_acc={task_route:.2f}",
            f"per_class={per_class}",
            f"stored_target_label_agree={None if target_agree is None else round(target_agree, 2)}",
            f"stored_target_entropy={None if target_entropy is None else round(target_entropy, 4)}",
            flush=True,
        )

        base = self.net.model if isinstance(self.net, _EBDRLogitBiasWrapper) else self.net
        linear_layers = [m for m in base.modules() if isinstance(m, nn.Linear)]
        if linear_layers:
            head = linear_layers[-1]
            norms = head.weight[:seen_end].detach().norm(dim=1).cpu().tolist()
            bias = head.bias[:seen_end].detach().cpu().tolist() if head.bias is not None else None
            print(
                "[CIFAR10-HEAD-DIAG]",
                f"tag={tag}",
                f"weight_norms={[round(v, 4) for v in norms]}",
                f"bias={None if bias is None else [round(v, 4) for v in bias]}",
                flush=True,
            )

    @torch.no_grad()
    def _c10_debug_test(self, dataset, tag: str, device: torch.device) -> None:
        """Measure seen-test accuracy immediately before and after balance training."""
        if not self._c10_debug_enabled():
            return
        loaders = getattr(dataset, "test_loaders", None)
        if not loaders:
            return

        seen_end = int(getattr(self, "n_seen_classes", 0))
        cpt = int(self.cpt)
        n_seen_tasks = max(1, int(getattr(self, "current_task", 0)) + 1)
        loaders = list(loaders)[:n_seen_tasks]

        was_training = self.net.training
        self.net.eval()
        class_accs, task_accs = [], []
        pred_task_counts = torch.zeros(n_seen_tasks, dtype=torch.long)

        for loader in loaders:
            correct_class = correct_task = total = 0
            for batch in loader:
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    continue
                xb = batch[0].to(device, non_blocking=True)
                yb = batch[1].long().to(device)
                out = self._forward_unbiased(xb)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                out = out[:, :seen_end]

                pred = out.argmax(1)
                correct_class += int((pred == yb).sum().item())

                task_id = torch.div(yb, cpt, rounding_mode="floor")
                local_start = task_id * cpt
                rows = torch.arange(yb.size(0), device=device)
                split = out.view(out.size(0), n_seen_tasks, cpt)
                local_pred = split[rows, task_id].argmax(1) + local_start
                correct_task += int((local_pred == yb).sum().item())

                pred_task = split.max(2).values.argmax(1).detach().cpu()
                pred_task_counts += torch.bincount(pred_task, minlength=n_seen_tasks)
                total += int(yb.numel())

            class_accs.append(100.0 * correct_class / max(total, 1))
            task_accs.append(100.0 * correct_task / max(total, 1))

        self.net.train(was_training)
        print(
            "[CIFAR10-TEST-DIAG]",
            f"tag={tag}",
            f"task={int(getattr(self, 'current_task', 0))}",
            f"class_il={[round(v, 2) for v in class_accs]}",
            f"class_il_mean={sum(class_accs) / max(len(class_accs), 1):.2f}",
            f"task_il={[round(v, 2) for v in task_accs]}",
            f"predicted_task_counts={pred_task_counts.tolist()}",
            flush=True,
        )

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
        dbg_balance_loss = 0.0
        dbg_balance_acc = 0.0
        dbg_balance_n = 0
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

                if self._c10_debug_enabled():
                    with torch.no_grad():
                        n_dbg = int(replay_labels.numel())
                        dbg_balance_loss += float(loss.detach().item()) * n_dbg
                        dbg_balance_acc += float(
                            (replay_logits.argmax(1) == replay_labels).float().mean().item()
                        ) * n_dbg
                        dbg_balance_n += n_dbg

                loss.backward()
                self.opt.step()
        finally:
            for group, lr in zip(self.opt.param_groups, old_lrs):
                if lr is not None:
                    group["lr"] = lr
            self.net.train(was_training)

        if self._c10_debug_enabled():
            print(
                "[CIFAR10-BALANCE-DIAG]",
                f"task={int(getattr(self, 'current_task', 0))}",
                f"steps={int(self._balance_steps)}",
                f"mean_loss={dbg_balance_loss / max(dbg_balance_n, 1):.4f}",
                f"sampled_buffer_acc={100.0 * dbg_balance_acc / max(dbg_balance_n, 1):.2f}",
                f"lr_scale={self._balance_lr_scale}",
                flush=True,
            )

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

    def _make_current_model_ebdr_scorer(self, device: torch.device) -> nn.Module:
        base = self.net.model if isinstance(self.net, _EBDRLogitBiasWrapper) else self.net
        scorer_base = copy.deepcopy(base).to(device)
        scorer_base.eval()
        for p in scorer_base.parameters():
            p.requires_grad_(False)
        mean, std = self._infer_dataset_norm_stats()
        output_perm = None

        if self._tinyimg_cur_to_ebdr is not None:
            output_perm = torch.tensor(
                _TINYIMG_EBDR_TO_MAMMOTH,
                dtype=torch.long,
                device=device,
            )

        scorer = _CurrentModelEBDRScorer(
            scorer_base,
            mean,
            std,
            output_perm=output_perm,
        ).to(device)
        scorer.eval()
        return scorer


    def _get_ebdr_protected_budget(self) -> int:
        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))

        # CIFAR-10 raw-selected LODE only: reserve exactly half of the existing
        # buffer for EBDR. The other half is a persistent sequence-wide
        # reservoir. Every non-LODE and non-CIFAR10 route keeps the old logic.
        if self._use_cifar10_lode_derpp():
            return max(1, capacity // 2)

        budget = int(getattr(self, "_ebdr_protected_budget", 0))
        if budget <= 0:
            budget = int(getattr(self.args, "buffer_size", 0))
        return max(1, min(budget, capacity))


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
        Since EBDR output order is score-ranked, this keeps top crops.
        """
        budget = self._get_ebdr_protected_budget()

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

            # For current/new classes, take new EBDR crops.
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

        if self._ebdr_debug:
            uniq, cnt = torch.unique(packed_y.detach().cpu(), return_counts=True)
            counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
            print(
                "[ErEBDR-DEBUG] adaptive EBDR protected rebuild:",
                f"budget={budget}",
                f"filled={packed_x.size(0)}",
                f"counts_head={list(counts.items())[:20]}",
                flush=True,
            )



    def _select_c10_boundary_mixed_ebdr(
        self,
        xs: torch.Tensor,
        ys: torch.Tensor,
        requested_counts: Dict[int, int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        CIFAR-10 raw-selected LODE route only.

        Build each protected class subset from two complementary parts:

          * easy/EBDR half: high-margin, correctly classified samples;
          * boundary half: correctly classified samples from the lower-middle
            margin range, excluding the most ambiguous tail.

        The selected samples are interleaved boundary/easy.  The adaptive
        buffer rebuild keeps a prefix when class quotas shrink, so this order
        preserves an approximately 50/50 mixture at later tasks instead of
        silently keeping only the easy half.

        No extra memory is used: the larger tensor exists only temporarily at
        end_task, and the protected buffer still receives exactly its original
        quota.
        """
        if xs is None or ys is None or xs.numel() == 0 or ys.numel() == 0:
            return xs, ys
        if not self._use_cifar10_lode_derpp():
            return xs, ys

        requested_counts = {
            int(c): max(0, int(n)) for c, n in requested_counts.items() if int(n) > 0
        }
        if not requested_counts:
            return xs[:0], ys[:0]

        was_training = self.net.training
        self.net.eval()
        logits_chunks: List[torch.Tensor] = []
        bs = int(getattr(self.args, "batch_size", 128) or 128)

        with torch.no_grad():
            for st in range(0, int(xs.size(0)), bs):
                xb_raw = xs[st:st + bs].to(device, non_blocking=True)
                xb = apply_transform(xb_raw, transform=self.transform)
                logits_chunks.append(self._forward_unbiased(xb).detach().cpu())

        self.net.train(was_training)
        if not logits_chunks:
            return xs, ys

        logits = torch.cat(logits_chunks, dim=0)
        ys_cpu = ys.detach().long().cpu()
        seen_end = min(
            int(logits.size(1)),
            max(int(getattr(self, "n_seen_classes", 0)), int(ys_cpu.max().item()) + 1),
        )
        if seen_end <= 1:
            return xs, ys

        seen_logits = logits[:, :seen_end]
        pred = seen_logits.argmax(dim=1)
        true_logits = seen_logits.gather(1, ys_cpu.view(-1, 1)).squeeze(1)
        other_logits = seen_logits.clone()
        other_logits.scatter_(1, ys_cpu.view(-1, 1), float("-inf"))
        margins = true_logits - other_logits.max(dim=1).values

        chosen_global: List[int] = []
        debug_parts = []

        for c in sorted(requested_counts):
            need = int(requested_counts[c])
            cls_idx = torch.nonzero(ys_cpu == c, as_tuple=False).view(-1)
            if need <= 0 or cls_idx.numel() == 0:
                continue

            need = min(need, int(cls_idx.numel()))
            cls_margin = margins.index_select(0, cls_idx)
            cls_correct = pred.index_select(0, cls_idx).eq(c)
            correct_local = torch.nonzero(cls_correct, as_tuple=False).view(-1)

            # Requested final composition: for an odd quota, give the extra
            # slot to boundary coverage (e.g. 25 -> 12 easy + 13 boundary).
            easy_need = need // 2
            boundary_need = need - easy_need

            selected_local: List[int] = []
            easy_local: List[int] = []
            boundary_local: List[int] = []

            if correct_local.numel() > 0:
                correct_margins = cls_margin.index_select(0, correct_local)

                # Easy half: largest margins.  A tiny EBDR-rank tie breaker
                # preserves the original backend preference when margins tie.
                easy_order = torch.argsort(correct_margins, descending=True)
                easy_take = min(easy_need, int(easy_order.numel()))
                easy_local = correct_local.index_select(0, easy_order[:easy_take]).tolist()

                easy_set = set(int(i) for i in easy_local)
                remaining_correct = torch.tensor(
                    [int(i) for i in correct_local.tolist() if int(i) not in easy_set],
                    dtype=torch.long,
                )

                if remaining_correct.numel() > 0 and boundary_need > 0:
                    rem_margins = cls_margin.index_select(0, remaining_correct)
                    rem_order = torch.argsort(rem_margins, descending=False)
                    remaining_correct = remaining_correct.index_select(0, rem_order)
                    rem_margins = rem_margins.index_select(0, rem_order)

                    # Exclude the lowest 10% of the correctly classified
                    # remainder.  These are the most ambiguous/noisy points.
                    # Select boundary samples around the 35th percentile,
                    # which is difficult enough to define a boundary without
                    # concentrating on extreme outliers.
                    n_rem = int(remaining_correct.numel())
                    low = min(n_rem - 1, int(np.floor(0.10 * n_rem)))
                    high = max(low + 1, int(np.ceil(0.65 * n_rem)))
                    high = min(n_rem, high)
                    band = remaining_correct[low:high]
                    band_margins = rem_margins[low:high]

                    if band.numel() > 0:
                        target_pos = min(
                            int(band.numel()) - 1,
                            max(0, int(round(0.35 * (int(band.numel()) - 1)))),
                        )
                        target_margin = band_margins[target_pos]
                        boundary_order = torch.argsort((band_margins - target_margin).abs())
                        take = min(boundary_need, int(boundary_order.numel()))
                        boundary_local = band.index_select(0, boundary_order[:take]).tolist()

            # Fallbacks keep the exact quota even when the model has few
            # correct candidates.  They preserve EBDR output order and never
            # duplicate a sample.
            already = set(int(i) for i in easy_local + boundary_local)
            if len(boundary_local) < boundary_need:
                candidates = [
                    int(i) for i in range(int(cls_idx.numel())) if int(i) not in already
                ]
                add = candidates[: boundary_need - len(boundary_local)]
                boundary_local.extend(add)
                already.update(add)

            if len(easy_local) < easy_need:
                candidates = [
                    int(i) for i in range(int(cls_idx.numel())) if int(i) not in already
                ]
                add = candidates[: easy_need - len(easy_local)]
                easy_local.extend(add)
                already.update(add)

            # Interleave boundary and easy so future prefix truncation keeps
            # both types.  Boundary starts first because odd quotas assign it
            # the extra slot.
            for i in range(max(len(boundary_local), len(easy_local))):
                if i < len(boundary_local):
                    selected_local.append(int(boundary_local[i]))
                if i < len(easy_local):
                    selected_local.append(int(easy_local[i]))

            if len(selected_local) < need:
                already = set(selected_local)
                selected_local.extend(
                    int(i)
                    for i in range(int(cls_idx.numel()))
                    if int(i) not in already
                )

            selected_local = selected_local[:need]
            selected_tensor = torch.tensor(selected_local, dtype=torch.long)
            selected_global = cls_idx.index_select(0, selected_tensor)
            chosen_global.extend(int(i) for i in selected_global.tolist())

            if self._ebdr_debug:
                easy_m = [float(cls_margin[i].item()) for i in easy_local[:easy_need]]
                boundary_m = [float(cls_margin[i].item()) for i in boundary_local[:boundary_need]]
                debug_parts.append(
                    (
                        c,
                        need,
                        len(easy_local[:easy_need]),
                        len(boundary_local[:boundary_need]),
                        float(np.mean(easy_m)) if easy_m else float("nan"),
                        float(np.mean(boundary_m)) if boundary_m else float("nan"),
                        int(correct_local.numel()),
                        int(cls_idx.numel()),
                    )
                )

        if not chosen_global:
            return xs[:0], ys[:0]

        chosen = torch.tensor(chosen_global, dtype=torch.long, device=xs.device)
        xs_out = xs.index_select(0, chosen)
        ys_out = ys.index_select(0, chosen.to(ys.device))

        if self._ebdr_debug:
            summary = {
                int(c): {
                    "keep": int(need),
                    "easy": int(ne),
                    "boundary": int(nb),
                    "easy_margin": round(float(em), 4) if np.isfinite(em) else None,
                    "boundary_margin": round(float(bm), 4) if np.isfinite(bm) else None,
                    "correct_pool": int(ncorr),
                    "pool": int(npool),
                }
                for c, need, ne, nb, em, bm, ncorr, npool in debug_parts
            }
            print(
                "[CIFAR10-EBDR-BOUNDARY-MIX]",
                f"task={int(self.current_task)}",
                f"seen_end={seen_end}",
                f"selected={int(xs_out.size(0))}",
                f"classes={summary}",
                flush=True,
            )

        return xs_out, ys_out


    def _patch_average_logits_for_composites(
        self,
        xs_raw: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Official EBDR-style replay target for composite images.

        Stored image:
            composite image

        Stored target:
            mean_s f_theta(patch_s)

        This is gated by --ebdr_target_mode patch_avg so old behavior is unchanged.
        """
        if xs_raw is None or xs_raw.numel() == 0:
            return torch.empty(0, device=device)

        factor = max(1, int(getattr(self, "_ebdr_factor", 1)))
        bs = int(getattr(self.args, "batch_size", 128) or 128)

        logits_chunks = []

        for st in range(0, xs_raw.size(0), bs):
            xb_raw = xs_raw[st:st + bs].to(device, non_blocking=True)

            # If factor=1, there is only one patch, so this equals f(image).
            if xb_raw.dim() != 4 or factor <= 1:
                xb = apply_transform(xb_raw, transform=self.transform)
                with self._amp_context(device):
                    out = self._forward_unbiased(xb)
                logits_chunks.append(out.detach().float())
                continue

            b, c, h, w = xb_raw.shape
            patch_list = []

            for i in range(factor):
                h0 = (i * h) // factor
                h1 = ((i + 1) * h) // factor

                for j in range(factor):
                    w0 = (j * w) // factor
                    w1 = ((j + 1) * w) // factor

                    patch = xb_raw[:, :, h0:h1, w0:w1]

                    # Resize each patch back to normal model input resolution.
                    patch = F.interpolate(
                        patch,
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )

                    patch_list.append(patch)

            patches = torch.stack(patch_list, dim=1)  # [B, K, C, H, W]
            b, k, c, h, w = patches.shape
            patches = patches.reshape(b * k, c, h, w)

            patches = apply_transform(patches, transform=self.transform)
            with self._amp_context(device):
                patch_logits = self._forward_unbiased(patches)
            patch_logits = patch_logits.detach().float().view(b, k, -1)

            avg_logits = patch_logits.mean(dim=1)
            logits_chunks.append(avg_logits)

        if not logits_chunks:
            return torch.empty(0, device=device)

        return torch.cat(logits_chunks, dim=0)


    def _preselect_distill_candidates(self, dataset, per_class):
        if self._ebdr_identity:
            return dataset, None
        targets = self._dataset_targets(dataset)
        if targets is None:
            return dataset, None

        cfg = self._ebdr.cfg
        gather_limit = cfg.get("gather_limit")
        if gather_limit is not None:
            batch_size = max(1, int(cfg.get("gather_bs", 256)))
            # The adapter gathers the whole batch that reaches the limit.
            batches = max(1, (int(gather_limit) + batch_size - 1) // batch_size)
            targets = targets[:batches * batch_size]

        mipc = max(int(cfg.get("mipc", 20)), per_class * self._ebdr_factor ** 2)
        classes, inverse, counts = torch.unique(
            targets, sorted=True, return_inverse=True, return_counts=True,
        )
        sampled = _sample_synthesis_candidates(targets, classes.tolist(), mipc, int(cfg.get("seed", 1)))
        if not sampled:
            return dataset, None

        # Decode scarce classes only once and preserve the candidate order and repeats.
        scarce_indices = (counts[inverse] < mipc).nonzero(as_tuple=True)[0]
        gather_indices = torch.cat([*sampled.values(), scarce_indices]).unique(sorted=True)
        candidate_indices = {
            label: torch.searchsorted(gather_indices, indices)
            for label, indices in sampled.items()
        }
        return Subset(dataset, gather_indices.tolist()), candidate_indices

    def _add_ebdr_current_task_to_protected_buffer(self, dataset, device: torch.device) -> None:
        """
        Distill the just-finished task with EBDR and write the resulting cropped/EBDR images
        into the protected part of the buffer. No raw not_aug_inputs are stored here.
        """
        if self._ebdr is None:
            raise RuntimeError("EBDR distiller was not initialized.")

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

        # Use a separate EBDR-label version only for EBDR distillation.
        distill_ds_ebdr = distill_ds_mammoth

        if self._tinyimg_cur_to_ebdr is not None and not self._ebdr_identity:
            self._ensure_tinyimg_mapping(distill_ds_mammoth, device, current_classes_mammoth)
            distill_ds_ebdr = self._LabelMapDataset(distill_ds_mammoth, self._tinyimg_cur_to_ebdr)
            tinyimg_label_map = True

        old_x, old_y, old_logits, old_task_labels = self._get_old_protected_pack()

        current_classes = current_classes_mammoth

        if self._ebdr_adaptive_quota:
            budget = self._get_ebdr_protected_budget()

            old_classes = []
            if old_y is not None and old_y.numel() > 0:
                old_classes = [int(c) for c in torch.unique(old_y.detach().cpu()).tolist()]

            seen_after = sorted(set(old_classes).union(current_classes))
            target_counts = self._adaptive_target_counts(seen_after, budget)

            per_class = max([target_counts.get(c, 0) for c in current_classes] + [0])
        else:
            target_counts = None
            per_class = int(self._ebdr_per_class)

        if per_class <= 0:
            return

        ebdr_teacher = self._make_current_model_ebdr_scorer(device)
        self._ebdr.cfg["teacher_model"] = ebdr_teacher

        # CIFAR-10 raw-selected route only:
        # rank raw images using only classes learned so far. This prevents
        # untrained future-class logits from affecting selection scores.
        if self._is_cifar10_raw_selected_route():
            self._ebdr.cfg["raw_score_seen_classes"] = int(self.n_seen_classes)

        # Boundary-mixed EBDR needs a temporary candidate pool.  The
        # persistent buffer size is unchanged; only end_task selection sees
        # up to 2x candidates per current class.
        distill_per_class = int(per_class)
        if self._use_cifar10_lode_derpp():
            max_pool = int(getattr(self.args, "ebdr_mipc", 300) or 300)
            distill_per_class = min(max_pool, max(int(per_class), 2 * int(per_class)))

        image_dataset = _unwrap_mammoth_dataset(raw_ds)
        previous_skip = getattr(image_dataset, "skip_not_aug", None)
        try:
            _set_raw_dataset_skip_not_aug(image_dataset, False)
            distill_ds_ebdr, candidate_indices = self._preselect_distill_candidates(
                distill_ds_ebdr, distill_per_class,
            )
            synth_ds = self._ebdr.distill(
                distill_ds_ebdr,
                per_class=distill_per_class,
                device=str(device),
                candidate_indices=candidate_indices,
            )
        finally:
            if previous_skip is not None:
                _set_raw_dataset_skip_not_aug(image_dataset, previous_skip)
            self._ebdr.cfg.pop("teacher_model", None)
            self._ebdr.cfg.pop("raw_score_seen_classes", None)
            del ebdr_teacher
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if len(synth_ds) == 0:
            return

        xs = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
        ys = torch.tensor([int(synth_ds[i][1]) for i in range(len(synth_ds))], dtype=torch.long)

        if tinyimg_label_map and self._tinyimg_ebdr_to_cur is not None:
            ys = self._tinyimg_ebdr_to_cur[ys]
            if int((ys < 0).any().item()):
                raise RuntimeError("TinyImageNet: some distilled labels could not be mapped back to current ids.")

        # Match Mammoth dataset resolution if the EBDR backend returned a different size.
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

        # Convert the temporary pool into the exact protected quota.
        # This is isolated to the CIFAR-10 raw-selected LODE route.
        if self._use_cifar10_lode_derpp():
            if self._ebdr_adaptive_quota and target_counts is not None:
                requested_current = {
                    int(c): int(target_counts.get(int(c), 0))
                    for c in current_classes
                    if int(target_counts.get(int(c), 0)) > 0
                }
            else:
                requested_current = {int(c): int(per_class) for c in current_classes}
            xs, ys = self._select_c10_boundary_mixed_ebdr(
                xs=xs,
                ys=ys,
                requested_counts=requested_current,
                device=device,
            )
            if xs.numel() == 0:
                return

        current_filled = int(getattr(self.buffer, "_protected_filled", 0))
        capacity = int(getattr(self.buffer, "buffer_size", self.args.buffer_size))

        if self._ebdr_adaptive_quota:
            write_n = int(xs.size(0))
        else:
            free = max(0, capacity - current_filled)
            if free <= 0:
                if self._ebdr_debug:
                    print("[ErEBDR-DEBUG] protected buffer is full; skipping new EBDR samples.")
                return

            write_n = min(int(xs.size(0)), free)
            if write_n < xs.size(0) and self._ebdr_debug:
                print(f"[ErEBDR-DEBUG] truncating EBDR samples {xs.size(0)} -> {write_n} due to protected capacity.")

        xs = xs[:write_n].detach()
        ys = ys[:write_n].detach().long()

        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            if self._ebdr_target_mode == "patch_avg":
                logits_add = self._patch_average_logits_for_composites(
                    xs[:write_n],
                    device=device,
                )
            else:
                logits_chunks = []
                bs = int(getattr(self.args, "batch_size", 128) or 128)
                for st in range(0, write_n, bs):
                    xb_raw = xs[st:st + bs].to(device, non_blocking=True)
                    xb = apply_transform(xb_raw, transform=self.transform)
                    with self._amp_context(device):
                        out = self._forward_unbiased(xb)
                    logits_chunks.append(out.detach().float())
                logits_add = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty(0, device=device)

            # XDER correction is only allowed when DER is actually enabled.
            # For official EBDR with der_weight=0, preserve the EBDR soft target.
            if float(self._der_weight) != 0.0 and self.current_task > 0 and logits_add.numel() > 0:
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

        if self._ebdr_adaptive_quota:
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

        if self._ebdr_debug:
            uniq, cnt = torch.unique(ys_add.detach().cpu(), return_counts=True)
            counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
            print(
                f"[ErEBDR-DEBUG] added EBDR protected samples={write_n} "
                f"protected={target_protected}/{capacity} counts={counts}"
            )

    def end_task(self, dataset) -> None:
        device = next(self.net.parameters()).device
        was_training = self.net.training

        if self._use_cifar10_lode_derpp():
            # CIFAR-10 LODE only: preserve the reservoir suffix permanently and
            # rebuild only the half-buffer EBDR prefix.
            if int(getattr(self, "current_task", 0)) == 0:
                self._stage_c10_lode_task1_reservoir_suffix()
            self._add_ebdr_current_task_to_protected_buffer(dataset, device)
            self._finalize_c10_lode_persistent_partition()
        elif self._store_raw_replay:
            self._xder_reduce_old_buffer()
            self._xder_add_current_task_to_buffer(dataset, device)
        else:
            self._add_ebdr_current_task_to_protected_buffer(dataset, device)

        if float(self._der_weight) != 0.0:
            self._xder_update_future_past_logits(device)

        # Flush the final training epoch and inspect the exact model before balance.
        self._c10_dbg_flush_epoch()
        self._c10_dbg_epoch_key = None
        self._c10_debug_test(dataset, "pre_balance", device)
        self._c10_debug_buffer("pre_balance", device)

        if (
            not self._use_cifar10_lode_derpp()
            and int(getattr(self, "_balance_steps", 0)) > 0
        ):
            self._consolidate_buffer(device)

        # This directly measures the gain or damage caused by balance steps.
        self._c10_debug_test(dataset, "post_balance", device)
        self._c10_debug_buffer("post_balance", device)

        self.update_counter = torch.zeros(
            int(getattr(self.args, "buffer_size", 0) or 0),
            device=self.buffer.device,
        )
        self.net.train(was_training)

        if self._ebdr_debug:
            try:
                labels_tensor = getattr(self.buffer, "labels", None)
                if labels_tensor is not None:
                    labels_cpu = labels_tensor[:len(self.buffer)].detach().cpu()
                    uniq, cnt = torch.unique(labels_cpu, return_counts=True)
                    counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
                    prot = int(getattr(self.buffer, "_protected_filled", getattr(self.buffer, "protected_size", 0)))
                    print(
                        f"[ErEBDR-DEBUG] buffer counts={counts} "
                        f"buffer_len={len(self.buffer)} protected_filled={prot}"
                    )
            except Exception as e:
                print(f"[ErEBDR-DEBUG] count computation failed: {e}")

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

        backbone_lr = float(getattr(self.args, "ebdr_backbone_lr", 1e-4))
        head_lr = getattr(self.args, "ebdr_head_lr", None)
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
        if self._paper_loss_past_only:
            max_c = min(max_c, int(self.n_past_classes))
            if max_c <= 0:
                return student_logits.new_zeros(())
        student_sub = student_logits[:, :max_c]
        stored_sub = stored_logits[:, :max_c].detach()

        soft_targets = F.softmax(stored_sub / temp, dim=1)
        student_log_probs = F.log_softmax(student_sub / temp, dim=1)

        return F.kl_div(student_log_probs, soft_targets, reduction="batchmean") * (temp * temp)


    def _c10_task_aware_paper_loss(
        self,
        student_logits: torch.Tensor,
        stored_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        CIFAR-10 raw-selected route only.

        For a replay sample from task t, compare soft targets only over classes
        that existed when task t finished:
            classes [0, (t + 1) * cpt)

        Task id is derived from the global hard class label, so this does not
        depend on optional buffer task-label metadata.
        """
        if (
            student_logits.numel() == 0
            or stored_logits.numel() == 0
            or labels.numel() == 0
        ):
            return student_logits.new_zeros(())

        temp = max(float(self._paper_loss_temp), 1e-6)
        cpt = max(1, int(self.cpt))
        max_c = min(int(student_logits.size(1)), int(stored_logits.size(1)))
        if max_c <= 0:
            return student_logits.new_zeros(())

        labels = labels.long()
        task_ids = torch.div(labels, cpt, rounding_mode="floor")

        weighted_sum = student_logits.new_zeros(())
        valid_count = 0

        for task_id in torch.unique(task_ids).tolist():
            task_id = int(task_id)
            if task_id < 0:
                continue

            mask = task_ids == task_id
            n_group = int(mask.sum().item())
            if n_group <= 0:
                continue

            end_c = min((task_id + 1) * cpt, max_c)
            if end_c <= 0:
                continue

            student_sub = student_logits[mask, :end_c]
            stored_sub = stored_logits[mask, :end_c].detach()

            soft_targets = F.softmax(stored_sub / temp, dim=1)
            student_log_probs = F.log_softmax(student_sub / temp, dim=1)

            group_kl = F.kl_div(
                student_log_probs,
                soft_targets,
                reduction="batchmean",
            ) * (temp * temp)

            weighted_sum = weighted_sum + group_kl * n_group
            valid_count += n_group

        if valid_count <= 0:
            return student_logits.new_zeros(())
        return weighted_sum / float(valid_count)


    @staticmethod
    def _lode_group_logits(
        logits: torch.Tensor,
        old_end: int,
    ) -> torch.Tensor:
        """Build the official two-group LODE logits: old classes vs remaining classes."""
        old_end = int(old_end)
        total_classes = int(logits.size(1))

        if old_end <= 0 or old_end >= total_classes:
            raise ValueError(
                f"LODE requires 0 < old_end < num_classes, got "
                f"old_end={old_end}, num_classes={total_classes}."
            )

        # Official LODE uses log-mean-exp, not plain log-sum-exp.
        # Subtracting log(group_size) removes the artificial prior caused by
        # unequal old/new group sizes (e.g. 2-vs-8 or 8-vs-2 classes).
        old_count = old_end
        new_count = total_classes - old_end
        old_group = (
            torch.logsumexp(logits[:, :old_end], dim=1)
            - float(np.log(old_count))
        )
        new_group = (
            torch.logsumexp(logits[:, old_end:], dim=1)
            - float(np.log(new_count))
        )
        return torch.stack((old_group, new_group), dim=1)

    @staticmethod
    def _lode_intra_class_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        old_end: int,
    ) -> torch.Tensor:
        """Official LODE intra-group CE over current-and-future class outputs."""
        masked_logits = logits.clone()
        masked_logits[:, :int(old_end)] = -1e9
        return F.cross_entropy(masked_logits, labels.long())

    def _sample_c10_lode_replay(
        self,
        size: int,
        device: torch.device,
        source: str = "mixed",
    ):
        """Sample CIFAR-10 LODE memory by region.

        source="mixed": equal EBDR/reservoir hard-label replay.
        source="reservoir": balanced persistent reservoir only for DER MSE.
        source="ebdr": protected EBDR only for paper soft-target KL.
        """
        if self.buffer.is_empty() or not hasattr(self.buffer, "logits"):
            return None
        if not hasattr(self.buffer, "examples") or not hasattr(self.buffer, "labels"):
            return None

        size = max(1, int(size))
        source = str(source).lower()

        if bool(getattr(self, "_c10_lode_partition_ready", False)):
            ebdr_budget, reservoir_start, reservoir_capacity = self._c10_lode_partition_layout()
            protected_count = min(
                int(getattr(self.buffer, "_protected_filled", 0)),
                ebdr_budget,
            )
            reservoir_count = min(
                int(getattr(self, "_c10_lode_reservoir_filled", 0)),
                reservoir_capacity,
            )
        else:
            protected_count = 0
            reservoir_start = 0
            reservoir_count = int(getattr(self, "_c10_lode_reservoir_filled", 0))

        def sample_region(start_idx: int, count: int, n: int) -> torch.Tensor:
            if count <= 0 or n <= 0:
                return torch.empty(0, dtype=torch.long, device=self.buffer.device)
            if count >= n:
                rel = torch.randperm(count, device=self.buffer.device)[:n]
            else:
                rel = torch.randint(
                    low=0,
                    high=count,
                    size=(n,),
                    device=self.buffer.device,
                )
            return rel.long() + int(start_idx)

        if source == "reservoir":
            indexes = sample_region(reservoir_start, reservoir_count, size)
        elif source == "ebdr":
            indexes = sample_region(0, protected_count, size)
        elif source == "mixed":
            if protected_count > 0 and reservoir_count > 0:
                n_protected = size // 2
                n_reservoir = size - n_protected
                indexes = torch.cat(
                    (
                        sample_region(0, protected_count, n_protected),
                        sample_region(reservoir_start, reservoir_count, n_reservoir),
                    ),
                    dim=0,
                )
                indexes = indexes[
                    torch.randperm(indexes.numel(), device=indexes.device)
                ]
            elif protected_count > 0:
                indexes = sample_region(0, protected_count, size)
            else:
                indexes = sample_region(reservoir_start, reservoir_count, size)
        else:
            raise ValueError(f"Unknown CIFAR-10 LODE replay source: {source}")

        if indexes.numel() == 0:
            return None

        buf_inputs = apply_transform(
            self.buffer.examples.index_select(
                0,
                indexes.to(self.buffer.examples.device),
            ),
            transform=self.transform,
        ).to(device)
        buf_labels = self.buffer.labels.index_select(
            0,
            indexes.to(self.buffer.labels.device),
        ).long().to(device)
        buf_logits = self.buffer.logits.index_select(
            0,
            indexes.to(self.buffer.logits.device),
        ).to(device)
        return buf_inputs, buf_labels, buf_logits

    def _observe_c10_lode_derpp(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        not_aug_inputs: torch.Tensor,
        epoch=None,
    ) -> float:
        """
        CIFAR-10 raw-selected EBDR + LODE-DER++ with a shared 500-slot buffer.

        Protected prefix: persistent, class-balanced EBDR-selected samples.
        Writable suffix: persistent class-balanced reservoir with historical logits.
        Hard-label CE uses both regions; DER MSE uses the reservoir region only;
        paper KL uses the EBDR region only.
        """
        device = self._get_device()
        labels = labels.long()

        self.opt.zero_grad(set_to_none=True)
        with self._amp_context(device):
            outputs = self._forward_unbiased(inputs)
        outputs = outputs.float()

        task_id = int(getattr(self, "current_task", 0))
        cpt = max(1, int(self.cpt))
        old_end = task_id * cpt

        # Current-stream objective.
        if task_id <= 0:
            loss = self.loss(outputs, labels)
        else:
            group_logits = self._lode_group_logits(outputs, old_end)
            group_targets = torch.ones(
                outputs.size(0),
                dtype=torch.long,
                device=outputs.device,
            )
            inter_loss = F.cross_entropy(group_logits, group_targets)
            intra_loss = self._lode_intra_class_loss(outputs, labels, old_end)
            loss = (
                (self._c10_lode_rho / float(task_id)) * inter_loss
                + self._c10_lode_c * intra_loss
            )

        replay_for_diag = None

        # Official DER++ replay terms are active whenever any stored samples exist,
        # including during Task 1 after the online suffix receives its first batch.
        replay_ce_batch = self._sample_c10_lode_replay(
            int(getattr(self.args, "minibatch_size", 32)),
            device,
            source="mixed",
        )
        if replay_ce_batch is not None:
            buf_inputs_ce, buf_labels_ce, buf_logits_ce = replay_ce_batch
            with self._amp_context(device):
                buf_outputs_ce = self._forward_unbiased(buf_inputs_ce)
            buf_outputs_ce = buf_outputs_ce.float()
            loss = loss + self._c10_lode_beta * self.loss(
                buf_outputs_ce,
                buf_labels_ce,
            )
            replay_for_diag = (buf_outputs_ce, buf_labels_ce, buf_logits_ce)

        replay_mse_batch = self._sample_c10_lode_replay(
            int(getattr(self.args, "minibatch_size", 32)),
            device,
            source="reservoir",
        )
        if replay_mse_batch is not None:
            buf_inputs_mse, buf_labels_mse, buf_logits_mse = replay_mse_batch
            with self._amp_context(device):
                buf_outputs_mse = self._forward_unbiased(buf_inputs_mse)
            buf_outputs_mse = buf_outputs_mse.float()
            loss = loss + self._c10_lode_alpha * F.mse_loss(
                buf_outputs_mse,
                buf_logits_mse.float(),
            )
            replay_for_diag = (buf_outputs_mse, buf_labels_mse, buf_logits_mse)

        # Activate the EBDR paper soft-target loss only on protected EBDR
        # exemplars. Reservoir logits remain reserved for DER's historical MSE.
        if float(self._paper_loss_weight) != 0.0:
            replay_ebdr_batch = self._sample_c10_lode_replay(
                int(getattr(self.args, "minibatch_size", 32)),
                device,
                source="ebdr",
            )
            if replay_ebdr_batch is not None:
                ebdr_inputs, ebdr_labels, ebdr_targets = replay_ebdr_batch
                with self._amp_context(device):
                    ebdr_outputs = self._forward_unbiased(ebdr_inputs)
                loss = loss + self._paper_loss_weight * self._c10_task_aware_paper_loss(
                    ebdr_outputs.float(),
                    ebdr_targets.float(),
                    ebdr_labels,
                )

        start = int(self.n_past_classes)
        end = int(self.n_seen_classes)
        if replay_for_diag is None:
            diag_outputs = diag_labels = diag_logits = None
        else:
            diag_outputs, diag_labels, diag_logits = replay_for_diag

        self._c10_dbg_record_batch(
            epoch=epoch,
            logits=outputs,
            labels=labels,
            start=start,
            end=end,
            buf_outputs=diag_outputs,
            buf_labels=diag_labels,
            buf_logits=diag_logits,
        )

        loss.backward()
        self.opt.step()

        # Match DER++: store the raw current sample and its pre-update logits after
        # every optimization step. These writes are restricted to the suffix.
        self._add_c10_lode_online_samples(
            examples=not_aug_inputs,
            labels=labels,
            logits=outputs,
        )

        return float(loss.detach().item())

    def observe(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        if self._use_cifar10_lode_derpp():
            kwargs.pop("task_id", None)
            return self._observe_c10_lode_derpp(
                inputs=inputs,
                labels=labels,
                not_aug_inputs=not_aug_inputs,
                epoch=epoch,
            )

        # Every non-LODE path, including all non-CIFAR10 datasets, executes
        # the exact pre-existing ER_EBDR observe implementation.
        return self._observe_existing(
            inputs=inputs,
            labels=labels,
            not_aug_inputs=not_aug_inputs,
            epoch=epoch,
            **kwargs,
        )

    def _sample_observe_replay(self, device):
        if self.buffer.is_empty() or not hasattr(self.buffer, "logits"):
            return None
        return self.buffer.get_data(
            int(getattr(self.args, "minibatch_size", 128)),
            transform=self.transform,
            return_index=True,
            device=device,
        )

    def _observe_existing(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        kwargs.pop("task_id", None)

        device = self._get_device()
        self.opt.zero_grad(set_to_none=True)
        batch = self._sample_observe_replay(device) if self._can_concat_forward else None
        buf_outputs = None
        if (
            batch is not None and len(batch) >= 4
            and batch[1].shape[1:] == inputs.shape[1:]
            and batch[1].dtype == inputs.dtype
        ):
            with self._amp_context(device):
                combined_logits = self._forward_unbiased(torch.cat((inputs, batch[1]), dim=0))
            logits, buf_outputs = combined_logits.float().split((inputs.size(0), batch[1].size(0)))
        else:
            with self._amp_context(device):
                logits = self._forward_unbiased(inputs)
            logits = logits.float()
        labels = labels.long()

        start, end = int(self.n_past_classes), int(self.n_seen_classes)
        local_labels = labels - start
        if start >= 0 and end > start and bool(((local_labels >= 0) & (local_labels < (end - start))).all()):
            loss = self.loss(logits[:, start:end], local_labels)
        else:
            loss = self.loss(logits, labels)

        if float(self._current_seen_ce_weight) != 0.0 and end > 0:
            if bool(((labels >= 0) & (labels < end)).all()):
                loss = loss + self._current_seen_ce_weight * self.loss(
                    logits[:, :end],
                    labels,
                )

        buf_labels = None
        if not self._can_concat_forward:
            batch = self._sample_observe_replay(device)
        if batch is not None and len(batch) >= 4:
            buf_idx, buf_inputs, buf_labels, buf_logits = batch[:4]
            buf_labels = buf_labels.long()
            buf_logits = buf_logits.float()
            if buf_outputs is None:
                with self._amp_context(device):
                    buf_outputs = self._forward_unbiased(buf_inputs)
                buf_outputs = buf_outputs.float()
            if float(self._replay_seen_ce_weight) != 0.0:
                seen_end = int(self.n_seen_classes)
                seen_mask = (buf_labels >= 0) & (buf_labels < seen_end)
                if bool(seen_mask.any()):
                    loss = loss + self._replay_seen_ce_weight * self.loss(
                        buf_outputs[seen_mask, :seen_end],
                        buf_labels[seen_mask],
                    )

            if float(self._der_weight) != 0.0:
                loss = loss + self._der_weight * F.mse_loss(buf_outputs, buf_logits)

            if float(self._paper_loss_weight) != 0.0:
                if self._is_cifar10_raw_selected_route():
                    paper_loss = self._c10_task_aware_paper_loss(
                        buf_outputs,
                        buf_logits,
                        buf_labels,
                    )
                else:
                    # Preserve the existing paper-loss behavior for every
                    # non-CIFAR10/raw-selected route.
                    paper_loss = self._paper_replay_soft_loss(
                        buf_outputs,
                        buf_logits,
                    )
                loss = loss + self._paper_loss_weight * paper_loss
            if int(self.n_past_classes) > 0:
                past_mask = buf_labels < int(self.n_past_classes)
                if bool(past_mask.any()):
                    loss = loss + self._replay_ce_weight * self.loss(
                        buf_outputs[past_mask, :int(self.n_past_classes)],
                        buf_labels[past_mask],
                    )

            if float(self._der_weight) != 0.0:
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

        self._c10_dbg_record_batch(
            epoch=epoch,
            logits=logits,
            labels=labels,
            start=start,
            end=end,
            buf_outputs=buf_outputs,
            buf_labels=buf_labels,
            buf_logits=buf_logits if 'buf_logits' in locals() else None,
        )

        loss.backward()
        self.opt.step()
        return float(loss.detach().item())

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
