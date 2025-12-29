from __future__ import annotations
import os
import sys
from typing import Any, Dict, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .er import Er
from utils.buffer import Buffer
from utils.protected_buffer import ProtectedBuffer
try:
    from RDED.validation.utils_lib import mix_aug as rded_mix_aug, ShufflePatches
except Exception:
    from validation.utils_lib import mix_aug as rded_mix_aug, ShufflePatches
try:
    from RDED.synthesize.utils_lib import load_model as rded_load_model
except Exception:
    from synthesize.utils_lib import load_model as rded_load_model
from argparse import Namespace
import torchvision.models as tv_models

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cl_utils.rded_adapter import RDEDDistiller


class ErRDED(Er):
    NAME = "er_rded"

    @staticmethod
    def get_parser(parser):
        parser = Er.get_parser(parser)
        g = parser.add_argument_group("RDED")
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
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super().__init__(backbone, loss, args, transform, dataset=dataset)
        assert isinstance(self.buffer, Buffer)

        # Replace default buffer with a protected buffer to pin distilled samples.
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

        cfg: Dict[str, Any] = dict(
            iters=int(args.rded_iters),
            lr=float(args.rded_lr),
            augment=bool(args.rded_augment),
            seed=int(args.rded_seed),
            gather_bs=int(args.rded_gather_bs),
            gather_workers=int(args.rded_gather_workers),
            identity=bool(getattr(args, "rded_identity", False)),
            debug=bool(getattr(args, "rded_debug", False)),
        )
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
            # Fallback to generic loader if arch is custom
            teacher = rded_load_model(model_name=arch, dataset=dataset_name, pretrained=False, classes=list(range(num_classes)))

        # CIFAR-style stem when applicable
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
        return teacher

    def _get_teacher_model(self, device: torch.device) -> Optional[nn.Module]:
        if self._teacher_model is None:
            self._teacher_model = self._build_teacher_from_ckpt(device)
        else:
            # ensure device is synced in case trainer moves devices
            cur_dev = next(self._teacher_model.parameters()).device
            if cur_dev != device:
                self._teacher_model = self._teacher_model.to(device)
        return self._teacher_model

    def _compute_kd_loss(self, mix_inputs: torch.Tensor, temperature: float) -> Optional[torch.Tensor]:
        device = mix_inputs.device
        teacher = self._get_teacher_model(device)
        if teacher is None:
            if self._rded_debug:
                print("[ErRDED-DEBUG] KD enabled but no teacher model available; skipping KD step.")
            return None

        with torch.no_grad():
            soft_mix_label = F.softmax(teacher(mix_inputs) / temperature, dim=1)

        student_logits = self.net(mix_inputs)
        soft_pred_mix_label = F.log_softmax(student_logits / temperature, dim=1)
        kd_loss = self._kd_criterion(soft_pred_mix_label, soft_mix_label) * (temperature * temperature)

        if self._rded_debug:
            sums = soft_mix_label.sum(dim=1)
            print(f"[ErRDED-DEBUG] KD soft labels: shape={tuple(soft_mix_label.shape)} min={float(soft_mix_label.min()):.4f} max={float(soft_mix_label.max()):.4f} sum_mean={float(sums.mean()):.4f}")

        return kd_loss

    def end_task(self, dataset) -> None:
        device = next(self.net.parameters()).device

        try:
            raw_ds = self._extract_indexable_train_ds(dataset)
        except Exception:
            raw_ds = getattr(dataset, "train_dataset", None) or dataset

        distill_ds: Dataset = self._XYDataset(raw_ds)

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
            synth_ds = self._rded.distill(distill_ds, per_class=per_class, device=str(device))
            if len(synth_ds) == 0:
                try:
                    super().end_task(dataset)
                except Exception:
                    pass
                return
            xs = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
            ys = torch.tensor([int(synth_ds[i][1]) for i in range(len(synth_ds))], dtype=torch.long)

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

        #xs = xs.float().clamp(0.0, 1.0)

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
        wrote = min(xs_add.shape[0], target_protected - current_filled)

        class_ids = torch.unique(ys_add).tolist()
        if self._rded_debug:
            print(f"[ErRDED-DEBUG] end_task: protected_wrote={wrote} xs={tuple(xs_add.shape)} classes={sorted(set(int(c) for c in class_ids))} buffer_len={len(self.buffer)} protected_size={self.buffer.protected_size} filled={getattr(self.buffer, '_protected_filled', None)}")
            # Debug per-class counts for protected vs unprotected regions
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

        device = self._get_device()
        real_inputs, real_labels = inputs, labels
        real_batch_size = real_inputs.shape[0]

        self.opt.zero_grad()

        buf_inputs = buf_labels = None
        if not self.buffer.is_empty():
            buf_inputs, buf_labels = self.buffer.get_data(
                self.args.minibatch_size, transform=self.transform, device=device
            )

        if buf_inputs is not None:
            train_inputs = torch.cat((real_inputs, buf_inputs), dim=0)
            train_labels = torch.cat((real_labels, buf_labels), dim=0)
        else:
            train_inputs, train_labels = real_inputs, real_labels

        outputs = self.net(train_inputs)
        ce_loss = self.loss(outputs, train_labels)

        kd_loss = None
        if self._kd_enabled:
            kd_source_inputs = buf_inputs if (self._kd_on_replay_only and buf_inputs is not None and buf_inputs.numel() > 0) else train_inputs
            if kd_source_inputs is not None and kd_source_inputs.numel() > 0:
                mix_inputs = kd_source_inputs
                if self._kd_shuffle is not None:
                    mix_inputs = self._kd_shuffle(mix_inputs)
                mix_inputs, _, _, _ = rded_mix_aug(mix_inputs, self._kd_mix_cfg, device=kd_source_inputs.device)
                if self._rded_debug:
                    print(f"[ErRDED-DEBUG] KD mix: source_shape={tuple(kd_source_inputs.shape)} mixed_shape={tuple(mix_inputs.shape)} mix_type={self._kd_mix_cfg.mix_type} temp={self._kd_temperature}")
                kd_loss = self._compute_kd_loss(mix_inputs, self._kd_temperature)

        total_loss = ce_loss
        if kd_loss is not None:
            total_loss = total_loss + self._kd_loss_weight * kd_loss

        total_loss.backward()
        self.opt.step()

        self.buffer.add_data(examples=not_aug_inputs, labels=real_labels[:real_batch_size])

        return float(total_loss.item())
