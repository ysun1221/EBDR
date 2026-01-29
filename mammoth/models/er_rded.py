from __future__ import annotations
import os
import sys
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
from synthesize.utils import load_model as rded_load_model
from argparse import Namespace
import torchvision.models as tv_models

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
        y = (x_raw - self.dst_mean) / self.dst_std

        return y 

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

    def __init__(self, perm: torch.Tensor):
        super().__init__()
        self.register_buffer("perm", perm.view(-1).long())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() >= 2 and x.size(1) == self.perm.numel():
            return x[:, self.perm, ...]
        return x


class ErRDED(Er):
    NAME = "er_rded"

    @staticmethod
    def get_parser(parser):
        parser = Er.get_parser(parser)
        g = parser.add_argument_group("RDED")
        g.add_argument("--ca_epochs", type=int, default=5)
        g.add_argument("--ca_with_logit_norm", type=float, default=0.1)

        g.add_argument("--use_ca", type=int, default=0)

        g.add_argument("--use_slow_learner", type=int, default=0)

        g.add_argument("--kd_region_kd", type=int, default=1)
        g.add_argument("--kd_region_resize", type=int, default=1)
        g.add_argument("--kd_region_sum", type=int, default=1)

        g.add_argument("--sl_lr_rps", type=float, default=1e-4, help="Slow learner LR for representation (backbone).")
        g.add_argument("--sl_lr_cls", type=float, default=1e-2, help="Slow learner LR for classifier head.")


        g.add_argument("--kd_k_batches", type=int, default=-1)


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
        g.add_argument("--rded_factor", type=int, default=2)
        g.add_argument("--rded_num_crop", type=int, default=5)
        g.add_argument("--rded_mipc", type=int, default=600)
        g.add_argument("--rded_input_size", type=int, default=32)
        g.add_argument("--rded_max_scale_crops", type=float, default=1.0)
        g.add_argument("--rded_arch_name", type=str, default=None)
        g.add_argument("--teacher_ckpt", type=str, default=None)
        g.add_argument("--rded_identity", action="store_true")
        g.add_argument("--rded_debug", action="store_true")
        g.add_argument("--kd_replay", type=int, default=0)
        g.add_argument("--kd_on_replay_only", type=int, default=1)
        g.add_argument("--kd_temperature", type=float, default=20.0)
        g.add_argument("--kd_mix_type", type=str, default="cutmix", choices=["mixup", "cutmix", "none"])
        g.add_argument("--kd_mixup", type=float, default=0.8)
        g.add_argument("--kd_cutmix", type=float, default=1.0)
        g.add_argument("--kd_loss_weight", type=float, default=1.0)
        g.add_argument("--kd_shuffle_patches", type=int, default=0)
        g.add_argument("--rded_store_raw_replay", type=int, default=0)
        g.add_argument("--rded_replay_steps", type=int, default=1)
        g.add_argument("--rded_replay_bs", type=int, default=0)
        g.add_argument("--rded_teacher_arch", type=str, default=None)
        g.add_argument("--rded_teacher_dataset", type=str, default="cifar100")
        g.add_argument("--rded_tinyimg_map_k", type=int, default=32)
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super().__init__(backbone, loss, args, transform, dataset=dataset)
        assert isinstance(self.buffer, Buffer)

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

        self._kd_region_kd = bool(int(getattr(args, "kd_region_kd", 1)))
        self._kd_region_resize = bool(int(getattr(args, "kd_region_resize", 1)))
        self._kd_region_sum = bool(int(getattr(args, "kd_region_sum", 1)))

        self._kd_k_batches = int(getattr(args, "kd_k_batches", -1))


        self._rded_per_class = int(args.rded_per_class)
        self._rded_identity = bool(getattr(args, "rded_identity", False))
        self._rded_debug = bool(getattr(args, "rded_debug", False))
        self._kd_enabled = bool(getattr(args, "kd_replay", False))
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

        self._rded_input_bridge: Optional[_DatasetNormToImageNetNorm] = None
        self._rded_src_mean = None
        self._rded_src_std = None
        if self._kd_enabled:
            src_mean, src_std = self._infer_dataset_norm_stats()
            if src_mean is not None and src_std is not None and not self._is_imagenet_stats(src_mean, src_std):
                self._rded_src_mean, self._rded_src_std = tuple(src_mean), tuple(src_std)
                self._rded_input_bridge = _DatasetNormToImageNetNorm(self._rded_src_mean, self._rded_src_std)
                self.net = nn.Sequential(self._rded_input_bridge, self.net)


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
            dataset_name = str(getattr(args, "rded_teacher_dataset", "cifar100")),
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

    def get_optimizer(self):
        use_sl = bool(int(getattr(self.args, "use_slow_learner", 0)))
        backbone_name = str(getattr(self.args, "backbone", "")).lower()
        if (not use_sl) or (backbone_name != "vit"):
            return super().get_optimizer()

        alpha = float(getattr(self.args, "sl_lr_rps", 1e-4))
        beta  = float(getattr(self.args, "sl_lr_cls", 1e-2))

        rps_params, head_params = [], []
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            if ("head" in lname) or ("fc" in lname) or ("classifier" in lname):
                head_params.append(p)
            else:
                rps_params.append(p)

        mom = float(getattr(self.args, "optim_mom", 0.0))
        wd  = float(getattr(self.args, "optim_wd", 0.0))

        if len(head_params) == 0 or len(rps_params) == 0:
            return torch.optim.SGD(self.net.parameters(), lr=beta, momentum=mom, weight_decay=wd)

        return torch.optim.SGD(
            [{"params": rps_params, "lr": alpha},
            {"params": head_params, "lr": beta}],
            momentum=mom,
            weight_decay=wd,
        )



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
                y = int(self.label_map[yi].item())
            return x, y

    class _LabelOffsetDataset(Dataset):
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
        if self._tinyimg_cur_to_rded is None or self._tinyimg_rded_to_cur is None:
            return

        target_labels = [int(c) for c in target_labels]
        if not target_labels:
            return

        cur_to_rded = self._tinyimg_cur_to_rded
        missing = [c for c in target_labels if 0 <= c < cur_to_rded.numel() and int(cur_to_rded[c].item()) < 0]
        if not missing:
            return

        teacher = self._get_teacher_model(device)
        if teacher is None:
            raise RuntimeError("TinyImageNet label mapping requires a teacher model.")

        use_bridge = self._rded_src_mean is not None and self._rded_src_std is not None
        if use_bridge:
            mean, std = self._infer_dataset_norm_stats()
            if mean is None or std is None:
                raise RuntimeError("TinyImageNet label mapping requires dataset MEAN/STD.")
            mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        else:
            mean_t = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            std_t = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

        label_to_row = {int(c): i for i, c in enumerate(missing)}
        logit_sums = torch.zeros((len(missing), 200), dtype=torch.float32, device=device)
        counts = torch.zeros((len(missing),), dtype=torch.long, device=device)
        k = max(1, int(self._tinyimg_map_k))

        loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)
        with torch.no_grad():
            for xb, yb in loader:
                if int(counts.min().item()) >= k:
                    break

                if not torch.is_tensor(yb):
                    yb = torch.as_tensor(yb)

                take = torch.zeros_like(yb, dtype=torch.bool)
                yb_cpu = yb.detach().cpu().tolist()
                for i, yi in enumerate(yb_cpu):
                    row = label_to_row.get(int(yi))
                    if row is None:
                        continue
                    if int(counts[row].item()) < k:
                        take[i] = True
                if not bool(take.any()):
                    continue

                xb = xb[take].to(device, non_blocking=True)
                yb_take = yb[take].to(device, non_blocking=True)
                if not xb.dtype.is_floating_point:
                    xb = xb.float()
                if float(xb.min()) >= -0.5 and float(xb.max()) <= 1.5:
                    xb = (xb - mean_t) / std_t

                logits = teacher(xb)
                if logits.dim() != 2 or logits.size(1) != 200:
                    raise RuntimeError(f"Expected teacher logits [B,200], got {tuple(logits.shape)}.")

                for logit_row, yi in zip(logits, yb_take):
                    c = int(yi.item())
                    row = label_to_row.get(c)
                    if row is None or int(counts[row].item()) >= k:
                        continue
                    logit_sums[row] += logit_row
                    counts[row] += 1

        for c in missing:
            row = label_to_row[c]
            if int(counts[row].item()) == 0:
                raise RuntimeError(f"Could not infer TinyImageNet mapping for current label {c}.")

            scores = logit_sums[row]
            ranked = torch.argsort(scores, descending=True).tolist()
            chosen_rded = None
            for cand in ranked[:50]:
                prev_cur = int(self._tinyimg_rded_to_cur[cand].item())
                if prev_cur < 0 or prev_cur == c:
                    chosen_rded = int(cand)
                    break
            if chosen_rded is None:
                chosen_rded = int(ranked[0])

            prev = int(self._tinyimg_cur_to_rded[c].item())
            if prev >= 0 and prev != chosen_rded and self._rded_debug:
                print(f"[ErRDED-DEBUG] tinyimg mapping changed for cur={c}: {prev} -> {chosen_rded}")

            self._tinyimg_cur_to_rded[c] = int(chosen_rded)
            self._tinyimg_rded_to_cur[int(chosen_rded)] = int(c)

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

    def _build_teacher_from_rded(self, device: torch.device) -> Optional[nn.Module]:
        if rded_load_model is None:
            return None
        dataset_key = (self._teacher_dataset or "cifar100").lower()
        arch = self._teacher_arch
        if not arch:
            arch = "resnet18_modified" if "cifar" in dataset_key or dataset_key == "tinyimagenet" else "resnet18"

        print("[ErRDED-DEBUG] teacher build:",
            f"dataset_key={dataset_key}",
            f"arch={arch}",
            f"expects_rded_order={'YES (official RDED)' if True else 'unknown'}")


        dataset_nclass = {
            "cifar10": 10,
            "cifar100": 100,
            "tinyimagenet": 200,
            "imagenet-r": 200,
        }
        nclass = int(dataset_nclass.get(dataset_key, 100))
        classes = list(range(nclass))
        teacher = rded_load_model(model_name=arch, dataset=dataset_key, pretrained=True, classes=classes)
        teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        return self._wrap_teacher_for_rded_input(teacher)

    def _build_teacher_from_ckpt(self, device: torch.device) -> Optional[nn.Module]:
        ckpt_path = getattr(self.args, "teacher_ckpt", None)
        if not ckpt_path:
            return None
        ckpt = torch.load(ckpt_path, map_location=device)
        arch = ckpt.get("arch", "resnet18")
        dataset_name = ckpt.get("dataset", "cifar100")
        num_classes = int(ckpt.get("num_classes", getattr(self, "num_classes", 100)))

        if arch == "resnet18":
            teacher = tv_models.resnet18(weights=None)
        elif arch == "resnet34":
            teacher = tv_models.resnet34(weights=None)
        else:
            teacher = rded_load_model(model_name=arch, dataset=dataset_name, pretrained=False, classes=list(range(num_classes)))

        if hasattr(teacher, "conv1"):
            teacher.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if hasattr(teacher, "maxpool"):
            teacher.maxpool = nn.Identity()
        if hasattr(teacher, "fc"):
            teacher.fc = nn.Linear(teacher.fc.in_features, num_classes)

        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        teacher.load_state_dict(state)
        teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        return self._wrap_teacher_for_rded_input(teacher)

    def _wrap_teacher_for_rded_input(self, teacher: nn.Module) -> nn.Module:
        modules = []
        if self._rded_src_mean is not None and self._rded_src_std is not None:
            bridge = _DatasetNormToImageNetNorm(self._rded_src_mean, self._rded_src_std).to(
                next(teacher.parameters()).device
            )
            modules.append(bridge)
        modules.append(teacher)

        base = teacher if len(modules) == 1 else nn.Sequential(*modules)
        wrapped = _TeacherWithRaw(base, permute=None)
        for p in wrapped.parameters():
            p.requires_grad = False
        wrapped.eval()
        return wrapped

    def _get_teacher_model(self, device: torch.device) -> Optional[nn.Module]:
        if self._teacher_model is None:
            self._teacher_model = self._build_teacher_from_ckpt(device) or self._build_teacher_from_rded(device)
        else:
            cur_dev = next(self._teacher_model.parameters()).device
            if cur_dev != device:
                self._teacher_model = self._teacher_model.to(device)
        return self._teacher_model

    def _compute_kd_loss(
        self,
        mix_inputs: torch.Tensor,
        temperature: float,
        teacher: Optional[nn.Module] = None,
    ) -> Optional[torch.Tensor]:
        device = mix_inputs.device
        teacher = teacher or self._get_teacher_model(device)
        if teacher is None:
            if self._rded_debug:
                print("[ErRDED-DEBUG] KD enabled but no teacher model available; skipping KD step.")
            return None

        T = float(temperature)
        factor = max(1, int(self._rded_factor))

        seen = None
        try:
            if hasattr(self.dataset, "get_offsets"):
                _, end_c = self.dataset.get_offsets(getattr(self, "current_task", 0))
                seen = int(end_c)
        except Exception:
            seen = None

        if seen is None:
            seen = (int(getattr(self, "current_task", 0)) + 1) * 10

        idx = torch.arange(seen, device=device)

        if self._kd_region_kd and factor > 1:
            B, C, H, W = mix_inputs.shape
            tiles = self._split_grid_regions(mix_inputs, factor=factor)
            M = factor * factor

            if self._kd_region_resize:
                tiles_in = F.interpolate(tiles, size=(H, W), mode="bilinear", align_corners=False)
            else:
                tiles_in = tiles

            student_logits = self.net(tiles_in)
            with torch.no_grad():
                teacher_logits = teacher(tiles_in)

            teacher_logits = teacher_logits.index_select(1, idx)
            student_logits = student_logits.index_select(1, idx)

            soft_t = F.softmax(teacher_logits / T, dim=1)
            log_s = F.log_softmax(student_logits / T, dim=1)
            kd = self._kd_criterion(log_s, soft_t) * (T * T)

            if self._kd_region_sum:
                kd = kd * float(M)

            if self._rded_debug:
                sums = soft_t.sum(dim=1)
                print(
                    f"[ErRDED-DEBUG] REGION KD soft labels: tiles={tuple(tiles_in.shape)} "
                    f"seen={seen} shape={tuple(soft_t.shape)} "
                    f"min={float(soft_t.min()):.4f} max={float(soft_t.max()):.4f} "
                    f"sum_mean={float(sums.mean()):.4f} M={M} kd={float(kd.detach().cpu()):.4f}"
                )
            return kd

        student_logits = self.net(mix_inputs)
        with torch.no_grad():
            teacher_logits = teacher(mix_inputs)

        teacher_logits = teacher_logits.index_select(1, idx)
        student_logits = student_logits.index_select(1, idx)

        soft_t = F.softmax(teacher_logits / T, dim=1)
        log_s = F.log_softmax(student_logits / T, dim=1)
        kd_loss = self._kd_criterion(log_s, soft_t) * (T * T)

        #sums = soft_t.sum(dim=1)
        #print(
        #    f"[ErRDED-DEBUG] KD soft labels: seen={seen} shape={tuple(soft_t.shape)} "
        #    f"min={float(soft_t.min()):.4f} max={float(soft_t.max()):.4f} sum_mean={float(sums.mean()):.4f}"
        #)
        return kd_loss

    def _maybe_build_slca_scheduler(self, optimizer):
        milestones = getattr(self.args, "lr_milestones", None)
        gamma = float(getattr(self.args, "sched_multistep_lr_gamma", 0.1))

        if milestones is None or (isinstance(milestones, (list, tuple)) and len(milestones) == 0):
            milestones = [40]
        milestones = [int(m) for m in milestones]

        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)


    def begin_task(self, dataset):
        if getattr(self, "_rded_debug", False):
            print(f"[DBG] ErRDED.begin_task called: current_task={getattr(self, 'current_task', None)}")

        try:
            super().begin_task(dataset)
        except Exception:
            pass

        use_sl = bool(int(getattr(self.args, "use_slow_learner", 0)))
        is_vit = (str(getattr(self.args, "backbone", "")).lower() == "vit")
        if use_sl and is_vit:
            self.custom_scheduler = self._maybe_build_slca_scheduler(self.opt)
        else:
            self.custom_scheduler = None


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




    def end_task(self, dataset) -> None:
        device = next(self.net.parameters()).device

        class _Distill224FromNotAug(Dataset):
            def __init__(self, base, out_size: int):
                self.base = base
                self.out_size = int(out_size)

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                item = self.base[idx]
                x224, y, x32 = item[0], item[1], item[2]
                if not torch.is_tensor(x32):
                    x32 = torch.as_tensor(x32)
                x = x32.unsqueeze(0).float()
                x = F.interpolate(x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
                x = x.squeeze(0)
                return x, y


        try:
            raw_ds = self._extract_indexable_train_ds(dataset)
        except Exception:
            raw_ds = getattr(dataset, "train_dataset", None) or dataset

        if int(self._rded_input_size) == 224:
            distill_ds = _Distill224FromNotAug(raw_ds, out_size=224)
        else:
            distill_ds = self._XYDataset(raw_ds)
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

        if self._tinyimg_cur_to_rded is not None and not self._rded_identity:
            cur_labels = self._seen_classes(distill_ds, device)
            self._ensure_tinyimg_mapping(distill_ds, device, cur_labels)
            distill_ds = self._LabelMapDataset(distill_ds, self._tinyimg_cur_to_rded)
            tinyimg_label_map = True

        per_class = int(self._rded_per_class)
        if per_class <= 0:
            try:
                super().end_task(dataset)
            except Exception:
                pass
            return

        seen = self._seen_classes(distill_ds, device)

        if self._rded_identity:
            target_classes = sorted(set(int(c) for c in seen)) if seen else []
            xs_list, ys_list = [], []
            if target_classes:
                class_counts = {c: 0 for c in target_classes}
                loader_real = DataLoader(distill_ds, batch_size=128, shuffle=True, num_workers=0)
                for xb, yb in loader_real:
                    for xi, yi in zip(xb, yb):
                        ci = int(yi.item()) if torch.is_tensor(yi) else int(yi)
                        if ci not in class_counts:
                            continue
                        if class_counts[ci] >= per_class:
                            continue
                        xs_list.append(xi)
                        ys_list.append(ci)
                        class_counts[ci] += 1
                    if all(v >= per_class for v in class_counts.values()):
                        break
            else:
                n_take = min(len(distill_ds), per_class)
                for i in range(n_take):
                    xi, yi = distill_ds[i]
                    xs_list.append(xi)
                    ys_list.append(int(yi.item()) if torch.is_tensor(yi) else int(yi))
            if not xs_list:
                try:
                    super().end_task(dataset)
                except Exception:
                    pass
                return
            xs = torch.stack(xs_list, dim=0)
            ys = torch.tensor(ys_list, dtype=torch.long)
        else:
            x0, y0 = self._XYDataset(raw_ds)[0]
            print("[DBG distill input]", tuple(x0.shape), float(x0.min()), float(x0.max()))

            synth_ds = self._rded.distill(distill_ds, per_class=per_class, device=str(device))

            x0, y0 = _Distill224FromNotAug(raw_ds, 224)[0]
            print("[DBG distill input]", tuple(x0.shape), float(x0.min()), float(x0.max()))

            if len(synth_ds) == 0:
                try:
                    super().end_task(dataset)
                except Exception:
                    pass
                return
            xs = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
            ys = torch.tensor([int(synth_ds[i][1]) for i in range(len(synth_ds))], dtype=torch.long)
            if tinyimg_label_map and self._tinyimg_rded_to_cur is not None:
                ys = self._tinyimg_rded_to_cur[ys]
                if int((ys < 0).any().item()):
                    raise RuntimeError("TinyImageNet: some distilled labels could not be mapped back to current ids.")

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

        xs_add = xs.detach().to(self.buffer.device, non_blocking=True)
        ys_add = ys.detach().to(self.buffer.device, non_blocking=True)

        current_filled = getattr(self.buffer, "_protected_filled", 0)
        target_protected = current_filled + xs_add.shape[0]
        if target_protected > self.buffer.buffer_size:
            if self._rded_debug:
                print(f"[ErRDED-DEBUG] protected region ({target_protected}) exceeds buffer size ({self.buffer.buffer_size}); clamping.")
            target_protected = self.buffer.buffer_size
        self.buffer.set_protected_size(target_protected)

        perm = torch.randperm(xs_add.shape[0], device=xs_add.device)
        xs_add = xs_add[perm]
        ys_add = ys_add[perm]

        self.buffer.add_data_protected(examples=xs_add, labels=ys_add)
        self._classifier_alignment_on_protected(device)
        wrote = min(xs_add.shape[0], target_protected - current_filled)

        class_ids = torch.unique(ys_add).tolist()
        if self._rded_debug:
            print(f"[ErRDED-DEBUG] end_task: protected_wrote={wrote} xs={tuple(xs_add.shape)} classes={sorted(set(int(c) for c in class_ids))} buffer_len={len(self.buffer)} protected_size={self.buffer.protected_size} filled={getattr(self.buffer, '_protected_filled', None)}")
            try:
                def _counts(t: torch.Tensor):
                    if t is None or t.numel() == 0:
                        return {}
                    uniq, cnt = torch.unique(t, return_counts=True)
                    return {int(k): int(v) for k, v in zip(uniq, cnt)}

                total_filled = len(self.buffer)
                prot_filled = min(getattr(self.buffer, "_protected_filled", 0), self.buffer.protected_size)

                labels_tensor = getattr(self.buffer, "labels", None)
                if labels_tensor is not None:
                    labels_cpu = labels_tensor.detach().cpu()
                    prot_counts = _counts(labels_cpu[:prot_filled])
                    unprot_counts = _counts(labels_cpu[self.buffer.protected_size:total_filled])
                    print(f"[ErRDED-DEBUG] counts: protected={prot_counts} unprotected={unprot_counts}")
            except Exception as e:
                print(f"[ErRDED-DEBUG] count computation failed: {e}")

        try:
            super().end_task(dataset)
        except Exception:
            pass

    def observe(self, inputs, labels, not_aug_inputs, epoch=None, **kwargs):
        kwargs.pop("task_id", None)
        if not hasattr(self, "_printed_sl_lrs"):
            self._printed_sl_lrs = True
            print("[SLCA] LRs:", [pg["lr"] for pg in self.opt.param_groups])


        device = self._get_device()
        real_inputs, real_labels = inputs, labels
        

        real_batch_size = real_inputs.shape[0]

        if self._rded_debug:
            teacher = self._get_teacher_model(device)
            with torch.no_grad():
                logits = teacher(real_inputs)
                cur_to_rded = self._tinyimg_cur_to_rded.to(device)
                uniq = torch.unique(real_labels).long()
                missing = uniq[cur_to_rded[uniq] < 0]

                print(f"[DBG MAP_COVER] mapped_n={int((cur_to_rded>=0).sum())} "
                    f"batch_uniq_minmax=({int(uniq.min())},{int(uniq.max())}) "
                    f"missing_n={int(missing.numel())} "
                    f"missing_head={missing[:10].tolist()}")

                if missing.numel() > 0:
                    print("[DBG STREAM_TEACHER] skip: mapping not ready for this batch")
                    teacher_probe_done = True 
                cur_ids = torch.nonzero(cur_to_rded >= 0, as_tuple=False).view(-1)
                if cur_ids.numel() != 0:
                    rded_ids = cur_to_rded[cur_ids]
                    logits_sub = logits.index_select(1, rded_ids)
                    pred_cur = cur_ids[logits_sub.argmax(dim=1)]
                    acc = (pred_cur == real_labels).float().mean().item()
                    print(f"[DBG STREAM_TEACHER] acc={acc*100:.2f}% y_minmax=({int(real_labels.min())},{int(real_labels.max())}) "
                        f"pred_minmax=({int(pred_cur.min())},{int(pred_cur.max())})")


        self.opt.zero_grad(set_to_none=True)

        outputs_real = self.net(real_inputs)
        ce_loss = self.loss(outputs_real, real_labels)

        total_loss = ce_loss
        raw_ce = None

        if self._store_raw_replay:
            if isinstance(self.buffer, ProtectedBuffer):
                raw_batch = self.buffer.get_data_unprotected(
                    size=int(self._rded_replay_bs),
                    transform=self.transform,
                    device=device,
                )
            else:
                raw_batch = self.buffer.get_data(
                    size=int(self._rded_replay_bs),
                    transform=self.transform,
                    device=device,
                )

            if raw_batch is not None:
                raw_x, raw_y = raw_batch[0], raw_batch[1]
                raw_logits = self.net(raw_x)
                raw_ce = self.loss(raw_logits, raw_y)
                total_loss = total_loss + raw_ce

                if self._rded_debug:
                    print(f"[DBG RAW CE] raw_x={tuple(raw_x.shape)} "
                        f"raw_y={int(raw_y.min())}..{int(raw_y.max())} raw_ce={raw_ce.item():.4f}")

        #  CE part
        total_loss.backward()
        self.opt.step()


        # replay kd step
        kd_loss_mean = None
        if self._kd_enabled and hasattr(self.buffer, "get_data_by_index") and not self.buffer.is_empty():
            teacher = self._get_teacher_model(device)
            if teacher is not None and int(self._rded_replay_steps) > 0:
                steps = int(self._rded_replay_steps)
                bs = int(self._rded_replay_bs) if int(self._rded_replay_bs) > 0 else int(self.args.minibatch_size)
                kd_losses: List[torch.Tensor] = []
                teacher_probe_done = False
                prot_filled = min(getattr(self.buffer, "_protected_filled", 0), getattr(self.buffer, "protected_size", 0))
                if prot_filled > 0:
                    bs = max(1, int(bs))
                    idx_all = torch.arange(prot_filled)
                    full_batches = (prot_filled + bs - 1) // bs

                    for _ in range(steps):
                        if self._kd_k_batches < 0:
                            if prot_filled > 1:
                                idx_pass = idx_all[torch.randperm(prot_filled)]
                            else:
                                idx_pass = idx_all

                            for start in range(0, prot_filled, bs):
                                idx = idx_pass[start:start + bs]
                                if idx.numel() == 0:
                                    continue

                                pin_batch = self.buffer.get_data_by_index(idx.tolist(), transform=None, device=device)
                                mix_inputs = pin_batch[0]
                                if self._rded_replay_transform is not None:
                                    mix_inputs = apply_transform(mix_inputs, transform=self._rded_replay_transform)
                                mix_inputs = self._mix_aug(mix_inputs)

                                self.opt.zero_grad(set_to_none=True)
                                kd_step = self._compute_kd_loss(mix_inputs, self._kd_temperature, teacher=teacher)
                                if kd_step is None:
                                    break
                                (self._kd_loss_weight * kd_step).backward()
                                self.opt.step()
                                kd_losses.append(kd_step.detach())

                        else:
                            k = max(0, int(self._kd_k_batches))
                            n_batches = min(k, full_batches)
                            if n_batches == 0:
                                continue

                            for _b in range(n_batches):
                                if prot_filled <= bs:
                                    idx = idx_all
                                else:
                                    idx = idx_all[torch.randperm(prot_filled)[:bs]]

                                pin_batch = self.buffer.get_data_by_index(idx.tolist(), transform=None, device=device)
                                mix_inputs = pin_batch[0]
                                if self._rded_replay_transform is not None:
                                    mix_inputs = apply_transform(mix_inputs, transform=self._rded_replay_transform)
                                mix_inputs = self._mix_aug(mix_inputs)

                                self.opt.zero_grad(set_to_none=True)
                                kd_step = self._compute_kd_loss(mix_inputs, self._kd_temperature, teacher=teacher)
                                if kd_step is None:
                                    break
                                (self._kd_loss_weight * kd_step).backward()
                                self.opt.step()
                                kd_losses.append(kd_step.detach())


                if kd_losses:
                    kd_loss_mean = torch.stack(kd_losses).mean()

        if self._store_raw_replay:
            self.buffer.add_data(examples=not_aug_inputs, labels=real_labels[:real_batch_size])

        loss_out = ce_loss.detach()
        if raw_ce is not None:
            loss_out = loss_out + raw_ce.detach()
        if kd_loss_mean is not None:
            loss_out = loss_out + float(self._kd_loss_weight) * kd_loss_mean
        return float(loss_out.item())


    def _classifier_alignment_on_protected(self, device: torch.device):

        use_ca = bool(int(getattr(self.args, "use_ca", 0)))
        use_sl = bool(int(getattr(self.args, "use_slow_learner", 0)))
        is_vit = (str(getattr(self.args, "backbone", "")).lower() == "vit")
        if not (use_ca and use_sl and is_vit):
            return

        prot_filled = min(getattr(self.buffer, "_protected_filled", 0),
                        getattr(self.buffer, "protected_size", 0))
        if prot_filled <= 0:
            return

        ca_epochs = int(getattr(self.args, "ca_epochs", 5))
        if ca_epochs <= 0:
            return

        tau = float(getattr(self.args, "ca_with_logit_norm", 0.0))
        beta = float(getattr(self.args, "sl_lr_cls", 1e-2))
        mom  = float(getattr(self.args, "optim_mom", 0.9))
        wd   = float(getattr(self.args, "optim_wd", 0.0))

        rps_params, head_params = [], []
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            if ("head" in lname) or ("fc" in lname) or ("classifier" in lname):
                head_params.append(p)
            else:
                rps_params.append(p)

        if not head_params:
            return

        for p in rps_params:
            p.requires_grad = False
        for p in head_params:
            p.requires_grad = True

        opt = torch.optim.SGD(head_params, lr=beta, momentum=mom, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ca_epochs)

        self.net.train()
        bs = min(64, prot_filled)

        for _ep in range(ca_epochs):
            perm = torch.randperm(prot_filled, device=device)
            for start in range(0, prot_filled, bs):
                idx = perm[start:start + bs]
                if idx.numel() == 0:
                    continue

                batch = self.buffer.get_data_by_index(idx.tolist(), transform=None, device=device)
                x, y = batch[0], batch[1].long()

                if self._rded_replay_transform is not None:
                    x = apply_transform(x, transform=self._rded_replay_transform)

                opt.zero_grad(set_to_none=True)
                logits = self.net(x)

                if tau > 0:
                    logits = logits / (logits.norm(dim=1, keepdim=True) + 1e-6) / tau

                loss = self.loss(logits, y)
                loss.backward()
                opt.step()

            sched.step()

        for p in rps_params:
            p.requires_grad = True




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
    def _split_grid_regions(x: torch.Tensor, factor: int) -> torch.Tensor:
        assert x.dim() == 4, f"Expected [B,C,H,W], got {tuple(x.shape)}"
        B, C, H, W = x.shape
        factor = max(1, int(factor))
        th, tw = H // factor, W // factor
        Hc, Wc = th * factor, tw * factor
        x = x[:, :, :Hc, :Wc]
        tiles = x.unfold(2, th, th).unfold(3, tw, tw) 
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).contiguous() 
        return tiles.view(B * factor * factor, C, th, tw)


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