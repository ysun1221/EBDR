#!/usr/bin/env python3
"""
Distill CIFAR-100 with RDED and evaluate with consistent normalization.

Example:
python scripts/eval_rded_cifar100_norm.py --rded_root ./RDED --ipc 10 --train_aug 1 --seed 1
"""
from __future__ import annotations
import argparse
import os
import random
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision
from torchvision import transforms
from torchvision.utils import save_image
from torchvision import models

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cl_utils.rded_adapter import RDEDDistiller

# CIFAR-100 stats used by both teacher and student to avoid normalization mismatch.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

NORM_NONE_MEAN = (0.0, 0.0, 0.0)
NORM_NONE_STD  = (1.0, 1.0, 1.0)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

# near the top of eval_rded_cifar100_norm.py
try:
    from RDED.synthesize.models import ConvNet
except Exception:
    try:
        from synthesize.models import ConvNet
    except Exception:
        ConvNet = None


def resolve_rded_root(user_root: str, main_py_rel: str) -> Path:
    """
    Be forgiving about relative paths (e.g., user runs inside RDED and passes ./RDED).
    Return a root that actually contains main_py_rel.
    """
    cand_roots = []
    p = Path(user_root).expanduser()
    cand_roots.append(p)
    cand_roots.append(p / "RDED")
    cand_roots.append(p.resolve())
    cand_roots.append(Path.cwd())
    cand_roots.append(Path.cwd().parent)
    if p.name.lower() == "rded":
        cand_roots.append(p.parent)
    cand_roots.append(Path(PROJECT_ROOT))
    cand_roots.append(Path(PROJECT_ROOT) / "RDED")

    seen = set()
    for root in cand_roots:
        if root in seen:
            continue
        seen.add(root)
        main_py = root / main_py_rel
        if main_py.exists():
            return main_py.parent.parent.resolve() if main_py_rel.count("/") > 0 else root.resolve()
    raise FileNotFoundError(f"Could not find {main_py_rel} under candidates: {[str(c) for c in cand_roots]}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class ShufflePatches(torch.nn.Module):
    def __init__(self, factor: int):
        super().__init__()
        self.factor = int(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [C,H,W] tensor
        f = self.factor
        if f <= 1:
            return x
        C, H, W = x.shape
        ps_h = H // f
        ps_w = W // f
        assert H % f == 0 and W % f == 0

        # split into grid patches
        patches = x.view(C, f, ps_h, f, ps_w).permute(1, 3, 0, 2, 4).contiguous()
        patches = patches.view(f * f, C, ps_h, ps_w)

        # shuffle patches
        idx = torch.randperm(f * f, device=x.device)
        patches = patches[idx]

        # reassemble
        patches = patches.view(f, f, C, ps_h, ps_w).permute(2, 0, 3, 1, 4).contiguous()
        return patches.view(C, H, W)


def make_train_transform_soft(train_aug: int, factor: int = 2, tensor_input: bool = True, input_size: int = 32, max_scale_crops: float = 1.0):
    ops = []
    if train_aug:
        ops += [
            transforms.RandomCrop(input_size, padding=4),
            #ShufflePatches(factor),
            #transforms.RandomResizedCrop(
             #   size=input_size,
              #  scale=(1.0 / factor, max_scale_crops),
               # antialias=True,
            #),
            transforms.RandomHorizontalFlip(),
        ]
    if not tensor_input:
        ops.append(transforms.ToTensor())
    #ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    ops.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(ops)


def make_train_transform(train_aug, tensor_input=True, factor=1, input_size=32,
                         min_scale_crops=0.08, max_scale_crops=1.0):
    ops = []
    if train_aug:
        ops += [
            transforms.RandomCrop(input_size, padding=4),
            #ShufflePatches(factor),  # harmless when factor=1
            #transforms.RandomResizedCrop(
             #   size=input_size,
              #  scale=(min_scale_crops, max_scale_crops),
               # antialias=True,
            #),
            transforms.RandomHorizontalFlip(),
        ]
    if not tensor_input:
        ops.append(transforms.ToTensor())
    #ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    ops.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(ops)


def make_test_transform(tensor_input: bool = False):
    ops = []
    if not tensor_input:
        ops.append(transforms.ToTensor())
    #ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    ops.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(ops)


def gather_dataset(dataset: Dataset, device: torch.device, batch_size: int, num_workers: int, limit: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    xs, ys = [], []
    seen = 0
    for batch in loader:
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError("Expected batches like (images, labels).")
        xb, yb = batch[0], batch[1]
        xb = xb.to(device=device, non_blocking=True)
        yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
        if xb.dtype not in (torch.float16, torch.float32, torch.float64):
            xb = xb.float()
        xs.append(xb)
        ys.append(yb)
        if limit is not None:
            seen += xb.shape[0]
            if seen >= limit:
                break
    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    return x, y


def print_stats(name: str, x: torch.Tensor, y: torch.Tensor) -> None:
    x_cpu = x.detach().cpu()
    y_cpu = y.detach().cpu()
    print(f"[{name}] x: shape={tuple(x_cpu.shape)} dtype={x_cpu.dtype} min={float(x_cpu.min()):.4f} max={float(x_cpu.max()):.4f} mean={float(x_cpu.mean()):.4f}")
    if y_cpu.dtype.is_floating_point and y_cpu.dim() == 2:
        print(f"[{name}] y: shape={tuple(y_cpu.shape)} dtype={y_cpu.dtype} row_sum[:5]={y_cpu[:5].sum(1).tolist()}")
        return
    if y_cpu.dim() == 1:
        uniq, cnt = torch.unique(y_cpu, return_counts=True)
        counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
    else:
        counts = f"soft row_sum_mean={float(y_cpu.sum(dim=1).mean()):.4f}"
    print(f"[{name}] y: shape={tuple(y_cpu.shape)} dtype={y_cpu.dtype} per-class={counts}")


def summarize_batch(tag: str, xb: torch.Tensor) -> None:
    xb_cpu = xb.detach().cpu()
    ch_mean = xb_cpu.mean(dim=(0, 2, 3))
    ch_std = xb_cpu.std(dim=(0, 2, 3))
    print(
        f"[{tag}] shape={tuple(xb_cpu.shape)} dtype={xb_cpu.dtype} "
        f"min={float(xb_cpu.min()):.4f} max={float(xb_cpu.max()):.4f} mean={float(xb_cpu.mean()):.4f} "
        f"ch_mean={ch_mean.tolist()} ch_std={ch_std.tolist()}"
    )


def build_model(arch: str, device: torch.device) -> nn.Module:
    arch = arch.lower()
    if arch == "convnet":
        from RDED.synthesize.models import ConvNet

        model = ConvNet(
            num_classes=100,
            net_norm="batch",
            net_depth=3,
            net_width=128,
            channel=3,
            net_act="relu",
            net_pooling="avgpooling",
            im_size=(32, 32),
        )
    # in build_model()
    elif arch == "resnet18":
        from torchvision.models import resnet18
        model = resnet18(weights=None, num_classes=100)

        # CIFAR fix (CRITICAL)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    else:
        raise ValueError("arch must be convnet or resnet18")
    return model.to(device)


def build_teacher(arch: str, device: torch.device, num_classes: int = 100) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights=None)
    elif arch == "resnet34":
        m = torchvision.models.resnet34(weights=None)
    else:
        raise ValueError("teacher arch must be resnet18 or resnet34")

    # CIFAR-style stem
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m.to(device)

def build_resnet18_cifar(num_classes: int) -> nn.Module:
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def build_resnet34_cifar(num_classes: int) -> nn.Module:
    m = models.resnet34(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def load_teacher(ckpt_path: str, arch: Optional[str], device: torch.device, num_classes: int = 100) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")

    arch_final = (arch or "").lower()
    if isinstance(ckpt, dict) and "arch" in ckpt:
        arch_final = str(ckpt["arch"]).lower()

    if arch_final == "resnet18":
        model = build_resnet18_cifar(num_classes)
    elif arch_final == "resnet34":
        model = build_resnet34_cifar(num_classes)
    elif arch_final == "convnet":
        if ConvNet is None:
            raise ValueError("ConvNet not available; make sure RDED is importable.")
        model = ConvNet(
            num_classes=num_classes,
            net_norm="batch",
            net_depth=3,
            net_width=128,
            channel=3,
            net_act="relu",
            net_pooling="avgpooling",
            im_size=(32, 32),
        )
    else:
        raise ValueError(f"Unsupported teacher arch '{arch_final}'")

    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model



class TensorLabelDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, transform=None):
        self.x = x
        self.y = y
        self.transform = transform

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        xi = self.x[idx]
        yi = self.y[idx]
        if self.transform is not None:
            xi = self.transform(xi)
        if torch.is_tensor(yi) and yi.dtype.is_floating_point:
            yi = yi.float()
        return xi, yi


def denorm_for_save(x: torch.Tensor) -> torch.Tensor:
    #mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    #std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)

    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)

    x_disp = x

    if x_disp.max() > 1.2 or x_disp.min() < -0.2:
        x_disp = x_disp * std + mean
    return x_disp.clamp(0.0, 1.0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if yb.dim() == 2:
            yb = yb.argmax(dim=1)
        pred = model(xb).argmax(dim=1)
        correct += int((pred == yb).sum())
        total += int(yb.numel())
    return 100.0 * correct / max(1, total)

def rand_bbox(W, H, lam):
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = max(1, int(W * cut_rat))
    cut_h = max(1, int(H * cut_rat))

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    # also enforce non-empty after clipping
    if x2 <= x1: x2 = min(W, x1 + 1)
    if y2 <= y1: y2 = min(H, y1 + 1)
    return x1, y1, x2, y2


def apply_cutmix(xb: torch.Tensor, yb: torch.Tensor, alpha: float = 1.0, p: float = 0.5):
    """
    xb: [B,C,H,W]
    yb: [B] (hard) or [B,K] (soft)
    returns: xb_mixed, y_a, y_b, lam
    """
    if alpha <= 0 or np.random.rand() > p:
        return xb, yb, yb, 1.0

    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(xb.size(0), device=xb.device)

    y_a = yb
    y_b = yb[rand_index]

    _, _, H, W = xb.shape
    x1, y1, x2, y2 = rand_bbox(W, H, lam)
    xb[:, :, y1:y2, x1:x2] = xb[rand_index, :, y1:y2, x1:x2]

    # adjust lambda based on actual area swapped
    lam = 1.0 - ((x2 - x1) * (y2 - y1) / (W * H))
    return xb, y_a, y_b, float(lam)

def train_model(
    model: nn.Module,
    train_ds: Dataset,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    train_loader: Optional[DataLoader] = None,
    teacher: Optional[nn.Module] = None,
    kd_alpha: float = 0.0,
    kd_temp: float = 1.0,
) -> Tuple[float, float]:
    if train_loader is None:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
    opt = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    printed_mode = False

    for _ in range(epochs):
        model.train()
        cutmix_alpha = 0.0  # paper-like
        cutmix_prob  = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # --- CutMix ---
            xb, y_a, y_b, lam = apply_cutmix(xb, yb, alpha=cutmix_alpha, p=cutmix_prob)

            if not printed_mode:
                print(f"[cutmix] lam={lam:.3f} (p={cutmix_prob}, alpha={cutmix_alpha})")


            opt.zero_grad(set_to_none=True)
            logits = model(xb)

            soft_targets = torch.is_floating_point(y_a) and y_a.dim() == 2

            if soft_targets:
                # soft labels are assumed to already be probabilities (sum to 1)
                y_mix = lam * y_a + (1.0 - lam) * y_b
                y_mix = y_mix.clamp_min(1e-12)
                y_mix = y_mix / y_mix.sum(dim=1, keepdim=True)

                #T = float(kd_temp)  # <-- IMPORTANT: match distiller's label temperature
                #log_p = F.log_softmax(logits / T, dim=1)
                #loss = F.kl_div(log_p, y_mix, reduction="batchmean") * (T * T)
                log_p = F.log_softmax(logits, dim=1)
                loss = -(y_mix * log_p).sum(dim=1).mean()

                if not printed_mode:
                    row_sum = y_mix.sum(dim=1)
                    #print(f"[train] USING SOFT labels (T={T}): {y_mix.shape} {y_mix.dtype}")
                    print(f"[train][soft] y_mix row_sum mean/min/max: "
                        f"{float(row_sum.mean()):.4f}/{float(row_sum.min()):.4f}/{float(row_sum.max()):.4f}")

            else:
                # hard labels: mix CE losses
                loss = lam * criterion(logits, y_a.long()) + (1.0 - lam) * criterion(logits, y_b.long())
                if not printed_mode:
                    print("[train] USING HARD labels + CutMix:", y_a.shape, y_a.dtype)

            printed_mode = True

            # ---- KD term (optional, helps a lot when KD teacher is strong) ----
            if teacher is not None and kd_alpha > 0:
                with torch.no_grad():
                    t_logits = teacher(xb)

                kd_loss = F.kl_div(
                    F.log_softmax(logits / kd_temp, dim=1),
                    F.softmax(t_logits / kd_temp, dim=1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)

                loss = (1.0 - kd_alpha) * loss + kd_alpha * kd_loss


            # If you still want KD, do it regardless of hard/soft labels (optional)
            # but at least do it in the hard-label branch as you currently do.
            loss.backward()
            opt.step()

        scheduler.step()

    test_acc = evaluate(model, test_loader, device)
    train_acc = evaluate(model, train_loader, device)
    return test_acc, train_acc


def sample_random_baseline(x: torch.Tensor, y: torch.Tensor, ipc: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=x.device).manual_seed(seed)
    classes = torch.unique(y).tolist()
    xs_list, ys_list = [], []
    for c in classes:
        idx = (y == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        perm = torch.randperm(idx.numel(), generator=g, device=idx.device)[:ipc]
        take = idx[perm]
        xs_list.append(x[take])
        ys_list.append(torch.full((take.numel(),), int(c), dtype=torch.long, device=x.device))
    if xs_list:
        xs = torch.cat(xs_list, dim=0)
        ys = torch.cat(ys_list, dim=0)
    else:
        xs = x[: ipc * max(1, len(classes))]
        ys = y[: xs.shape[0]]
    return xs, ys


def main():
    ap = argparse.ArgumentParser("CIFAR-100 RDED eval with consistent normalization")
    ap.add_argument("--norm", type=str, default="cifar100", choices=["none", "cifar100", "imagenet"])
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--rded_root", type=str, required=True)
    ap.add_argument("--teacher_ckpt", type=str, default=None)
    ap.add_argument("--kd_teacher_ckpt", type=str, default=None,
                help="Checkpoint used ONLY for KD during student training (can differ from distillation teacher_ckpt).")

    ap.add_argument("--output_dir", type=str, default="distill_outputs")

    ap.add_argument("--ipc", type=int, default=10)
    ap.add_argument("--rded_per_class", type=int, default=None)
    ap.add_argument("--rded_iters", type=int, default=2000)
    ap.add_argument("--rded_lr", type=float, default=0.05)
    ap.add_argument("--rded_augment", type=int, default=1)
    ap.add_argument("--rded_seed", type=int, default=None)
    ap.add_argument("--rded_gather_bs", type=int, default=256)
    ap.add_argument("--rded_gather_workers", type=int, default=4)
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--num_crop", type=int, default=5)
    ap.add_argument("--mipc", type=int, default=300)
    ap.add_argument("--debug", action="store_true")

    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train_aug", type=int, default=1, choices=[0, 1])
    ap.add_argument("--arch", type=str, default="convnet", choices=["convnet", "resnet18"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--use_soft_labels", type=int, default=0, choices=[0, 1])
    ap.add_argument("--kd_temp", type=float, default=4.0)
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_teacher_arch", type=str, default=None)
    ap.add_argument("--eval_teacher", type=int, default=0, choices=[0, 1])
    ap.add_argument("--select_strategy", type=str, default="mixed",
                    choices=["current", "proto_closest", "kcenter", "mixed"])
    ap.add_argument("--purity_filter", type=int, default=1, choices=[0, 1])

    ap.add_argument("--run_random_baseline", type=int, default=0)

    args = ap.parse_args()
    global MEAN, STD
    if args.norm == "none":
        MEAN, STD = NORM_NONE_MEAN, NORM_NONE_STD
    elif args.norm == "cifar100":
        MEAN, STD = CIFAR100_MEAN, CIFAR100_STD
    else:
        MEAN, STD = IMAGENET_MEAN, IMAGENET_STD

    import sys
    sys.argv = [sys.argv[0]]

    device_str = args.device
    if device_str is None:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    set_seed(args.seed)

    print(f"Using device: {device}")

    teacher_model: Optional[nn.Module] = None
    train_raw = torchvision.datasets.CIFAR100(
        root=args.data_root,
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    img0, y0 = train_raw[0]
    print("DEBUG VERSION")
    print(type(img0), img0.min().item(), img0.max().item())

    test_ds = torchvision.datasets.CIFAR100(
        root=args.data_root,
        train=False,
        download=True,
        transform=make_test_transform(tensor_input=False),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    gather_device = torch.device("cpu")
    x_train, y_train = gather_dataset(
        train_raw,
        device=gather_device,
        batch_size=args.rded_gather_bs,
        num_workers=args.rded_gather_workers,
    )
    print_stats("gathered_train", x_train, y_train)

    per_class = int(args.rded_per_class) if args.rded_per_class is not None else int(args.ipc)

    train_tf = make_train_transform(args.train_aug, tensor_input=True, factor=args.factor, input_size=32, max_scale_crops=1.0)
    train_tf_soft = make_train_transform_soft(args.train_aug, factor=args.factor, tensor_input=True)


    teacher_model: Optional[nn.Module] = None
    if args.teacher_ckpt:
        teacher_model = load_teacher(args.teacher_ckpt, arch=args.kd_teacher_arch, device=device, num_classes=100)
        kd_ckpt = args.kd_teacher_ckpt or args.teacher_ckpt
        if kd_ckpt:
            teacher_model = load_teacher(
                kd_ckpt,
                arch=args.kd_teacher_arch,
                device=device,
                num_classes=100
            )
            if args.eval_teacher:
                teacher_acc = evaluate(teacher_model, test_loader, device)
                print(f"[teacher] Test acc: {teacher_acc:.2f}% (arch={args.kd_teacher_arch})")
        # Debug A: teacher on initial real samples with exact train_tf
        g = torch.Generator(device=x_train.device).manual_seed(args.seed + 7)
        idxs = []
        for c in torch.unique(y_train):
            cand = (y_train == c).nonzero(as_tuple=True)[0]
            if cand.numel() == 0:
                continue
            take = cand[torch.randperm(cand.numel(), generator=g)[:per_class]]
            idxs.append(take)
        if idxs:
            idxs = torch.cat(idxs, dim=0)
            x_pre = x_train[idxs]
            y_pre = y_train[idxs]
            pre_ds = TensorLabelDataset(x_pre, y_pre, transform=train_tf)
            pre_loader = DataLoader(pre_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
            pre_acc = evaluate(teacher_model, pre_loader, device)
            print(f"[teacher][pre-distill] Acc on selected real samples (train_tf): {pre_acc:.2f}%")
    cfg = dict(
        iters=int(args.rded_iters),
        lr=float(args.rded_lr),
        lr_temp=1.0,
        augment=bool(args.rded_augment),
        seed=int(args.rded_seed) if args.rded_seed is not None else int(args.seed),
        gather_bs=int(args.rded_gather_bs),
        gather_workers=int(args.rded_gather_workers),
        factor=int(args.factor),
        num_crop=int(args.num_crop),
        mipc=int(args.mipc),
        full=True,  # force in-memory path for CIFAR
        debug=bool(args.debug),
        select_strategy=str(args.select_strategy),
        purity_filter=bool(args.purity_filter),
        use_soft_labels=bool(args.use_soft_labels),
        kd_temp=float(args.kd_temp),
        teacher_arch=str(args.kd_teacher_arch) if args.kd_teacher_arch else None,
        selector_bs=int(args.rded_gather_bs),
    )
    if args.teacher_ckpt:
        cfg["teacher_ckpt"] = args.teacher_ckpt
    cfg["teacher_arch"] = str(args.kd_teacher_arch) if args.kd_teacher_arch else None

    main_py_rel = "scripts/rded_bridge.py"
    try:
        rded_root_resolved = resolve_rded_root(args.rded_root, main_py_rel=main_py_rel)
    except FileNotFoundError as e:
        print(f"[error] {e}")
        return

    print(f"Using RDED root: {rded_root_resolved}")

    distiller = RDEDDistiller(
        cfg=cfg,
        rded_root=str(rded_root_resolved),
        main_py_rel=main_py_rel,
        backend=None,
    )

    distill_input = TensorDataset(x_train, y_train)
    print(f"Distilling ipc={per_class} ...")
    synth_ds = distiller.distill(distill_input, per_class=per_class, device=device)
    x_s = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
    items_y = [synth_ds[i][1] for i in range(len(synth_ds))]
    if torch.is_tensor(items_y[0]) and items_y[0].dtype.is_floating_point and items_y[0].dim() == 1:
        y_s = torch.stack([yy.detach().cpu().float() for yy in items_y], dim=0)  # [N,K]
    else:
        y_s = torch.tensor([int(yy) for yy in items_y], dtype=torch.long)        # [N]

    # ---- Ensure soft labels are valid probabilities ----
    if torch.is_tensor(y_s) and y_s.dim() == 2:
        with torch.no_grad():
            y_min = float(y_s.min())
            y_max = float(y_s.max())
            row_sum = y_s.sum(dim=1)
            rs_mean = float(row_sum.mean())
            rs_min = float(row_sum.min())
            rs_max = float(row_sum.max())

        print_stats("distilled_pre_fix", x_s, y_s)
        print(f"[distilled_pre_fix] y range=({y_min:.4f},{y_max:.4f}) row_sum mean/min/max={rs_mean:.4f}/{rs_min:.4f}/{rs_max:.4f}")

        # Heuristic: if labels aren't in [0,1] OR row sums aren't ~1, treat as logits and softmax them.
        needs_softmax = (y_min < -1e-4) or (y_max > 1.0 + 1e-4) or (abs(rs_mean - 1.0) > 1e-2)

        if needs_softmax:
            # Convert logits -> probabilities
            y_s = F.softmax(y_s, dim=1)
            print("[distilled_fix] Applied softmax to y_s (treated as logits).")
        else:
            # Already probs; just renormalize to be safe
            y_s = y_s.clamp_min(1e-12)
            y_s = y_s / y_s.sum(dim=1, keepdim=True)
            print("[distilled_fix] Renormalized y_s (treated as probs).")

        with torch.no_grad():
            row_sum2 = y_s.sum(dim=1)
            print(f"[distilled_fix] row_sum mean/min/max={float(row_sum2.mean()):.4f}/{float(row_sum2.min()):.4f}/{float(row_sum2.max()):.4f}")
            maxp = y_s.max(dim=1).values
            ent = -(y_s.clamp_min(1e-12) * y_s.clamp_min(1e-12).log()).sum(dim=1)
            print(f"[distilled_fix] maxP mean={float(maxp.mean()):.4f} min={float(maxp.min()):.4f} max={float(maxp.max()):.4f} | entropy mean={float(ent.mean()):.4f}")

        print_stats("distilled", x_s, y_s)
    else:
        print_stats("distilled", x_s, y_s)
        print(f"[distilled] labels are hard int64, shape={tuple(y_s.shape)}")

    if float(x_s.min()) < -1e-3 or float(x_s.max()) > 1.0 + 1e-3:
        print(f"[warn] distilled images outside [0,1]: min={float(x_s.min()):.4f} max={float(x_s.max()):.4f}")
    else:
        print("[distilled] images within [0,1] before normalization")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(x_s.cpu(), out_dir / "x_distilled.pt")
    torch.save(y_s.cpu(), out_dir / "y_distilled.pt")
    grid = denorm_for_save(x_s.detach().cpu())
    save_image(x_s[:64], out_dir / "grid_raw.png", nrow=8)
    save_image(denorm_for_save(x_s[:64]), out_dir / "grid_denorm_for_save.png", nrow=8)

    save_image(grid[:64], out_dir / "distilled_grid.png", nrow=8)
    print(f"Saved distilled tensors and grid to {out_dir}")

    # Decide transform BEFORE building datasets/loaders
    soft_labels_present = torch.is_tensor(y_s) and y_s.dim() == 2 and y_s.dtype.is_floating_point
    active_train_tf = train_tf_soft if soft_labels_present else train_tf

    distilled_train_ds = TensorLabelDataset(x_s, y_s, transform=active_train_tf)

    distilled_train_loader = DataLoader(
        distilled_train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    sanity_loader = DataLoader(
        distilled_train_ds,
        batch_size=min(int(args.batch_size), len(distilled_train_ds)),
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )


    # Sanity check: values before/after transforms to catch normalization bugs.
    raw_preview = x_s[: min(len(x_s), int(args.batch_size))]
    summarize_batch("sanity/raw_before_transform", raw_preview)
    try:
        batch_after, _ = next(iter(sanity_loader))
        summarize_batch("sanity/after_train_transform", batch_after)
    except StopIteration:
        print("[sanity] distilled dataset empty?")

    epochs = int(args.epochs) if args.epochs is not None else (500 if args.arch == "resnet18" else 1000)


    use_kd_student = bool(args.use_soft_labels) and teacher_model is not None and (not soft_labels_present)
    if bool(args.use_soft_labels) and teacher_model is None:
        print("[warn] --use_soft_labels set but no --teacher_ckpt provided or failed to load; disabling KD.")
    if soft_labels_present and use_kd_student:
        print("[warn] Soft labels provided; skipping additional KD.")

    if teacher_model is not None:
        teacher_train_eval_loader = DataLoader(
            distilled_train_ds,
            batch_size=256,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
        t_acc_train_tf = evaluate(teacher_model, teacher_train_eval_loader, device)
        print(f"[teacher] Acc on distilled train_loader (active_train_tf={'soft' if soft_labels_present else 'hard'}): {t_acc_train_tf:.2f}%")
        distilled_eval_ds = TensorLabelDataset(
            x_s, y_s, transform=make_test_transform(tensor_input=True)  # normalize for teacher
        )
        distilled_eval_loader = DataLoader(distilled_eval_ds, batch_size=256, shuffle=False, num_workers=2)
        t_acc_distilled = evaluate(teacher_model, distilled_eval_loader, device)
        print(f"[teacher] Acc on distilled set: {t_acc_distilled:.2f}%")

    model = build_model(args.arch, device)
    if hasattr(model, "fc") and hasattr(model.fc, "weight"):
        print("[student] init fc weight mean/std:",
              float(model.fc.weight.mean()), float(model.fc.weight.std()))
    test_acc, train_acc = train_model(
        model,
        distilled_train_ds,
        test_loader,
        device=device,
        epochs=epochs,
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        momentum=float(args.momentum),
        weight_decay=float(args.weight_decay),
        train_loader=distilled_train_loader,
        #teacher=teacher_model if use_kd_student else None,
        teacher=teacher_model if (teacher_model is not None and args.kd_alpha > 0) else None,
        #kd_alpha=float(args.kd_alpha) if use_kd_student else 0.0,
        kd_alpha=float(args.kd_alpha) if (teacher_model is not None) else 0.0,
        kd_temp=float(args.kd_temp),
    )
    print(f"[RDED] Test acc: {test_acc:.2f}% | Train acc: {train_acc:.2f}%")

    if args.run_random_baseline:
        xr, yr = sample_random_baseline(x_train, y_train, ipc=per_class, seed=args.seed + 123)
        print_stats("random_baseline", xr, yr)
        rand_ds = TensorLabelDataset(xr, yr, transform=train_tf)
        rand_loader = DataLoader(
            rand_ds,
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        model_rand = build_model(args.arch, device)
        rand_test_acc, rand_train_acc = train_model(
            model_rand,
            rand_ds,
            test_loader,
            device=device,
            epochs=epochs,
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            train_loader=rand_loader,
            #teacher=teacher_model if use_kd_student else None,
            teacher=teacher_model if (teacher_model is not None and args.kd_alpha > 0) else None,
            #kd_alpha=float(args.kd_alpha) if use_kd_student else 0.0,
            kd_alpha=float(args.kd_alpha) if (teacher_model is not None) else 0.0,
            kd_temp=float(args.kd_temp),
        )
        print(f"[Random] Test acc: {rand_test_acc:.2f}% | Train acc: {rand_train_acc:.2f}%")
        if teacher_model is not None:
            rand_eval_loader = DataLoader(rand_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
            t_acc_rand = evaluate(teacher_model, rand_eval_loader, device)
            print(f"[teacher] Acc on random baseline (train_tf): {t_acc_rand:.2f}%")
        print(f"Comparison: RDED={test_acc:.2f}% vs Random={rand_test_acc:.2f}%")


if __name__ == "__main__":
    main()
