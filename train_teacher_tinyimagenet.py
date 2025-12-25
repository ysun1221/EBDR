#!/usr/bin/env python3
"""
train_teacher_tinyimg_processed.py

Train TinyImageNet teacher(s) from Mammoth "processed" TinyImageNet:
  <data_root>/processed/x_train_01.npy ... x_train_20.npy
  <data_root>/processed/y_train_01.npy ... y_train_20.npy
  <data_root>/processed/x_val_01.npy   ... x_val_20.npy
  <data_root>/processed/y_val_01.npy   ... y_val_20.npy

Images in x_*.npy are assumed float32 in [0,1] with shape (N,64,64,3).
"""

from __future__ import annotations
import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image


# -------------------------
# Stats (aligned to Mammoth seq_tinyimg)
# -------------------------
TINY_IMAGENET_MEAN = (0.4802, 0.4480, 0.3975)
TINY_IMAGENET_STD = (0.2770, 0.2691, 0.2821)
TINY_NUM_CLASSES = 200


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# -------------------------
# Processed dataset reader
# -------------------------
class TinyImgProcessed(Dataset):
    """
    Reads Mammoth TinyImageNet processed .npy shards.
    Expects x_* arrays: float in [0,1], shape (N,64,64,3), RGB.
    """
    def __init__(self, root: str | Path, split: str, transform=None):
        root = Path(root)
        proc = root / "processed"
        if not proc.exists():
            raise FileNotFoundError(f"Missing processed/ at: {proc}")

        assert split in ("train", "val")
        self.transform = transform

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for i in range(1, 21):
            x_path = proc / f"x_{split}_{i:02d}.npy"
            y_path = proc / f"y_{split}_{i:02d}.npy"
            if not x_path.exists() or not y_path.exists():
                raise FileNotFoundError(f"Missing shard: {x_path} or {y_path}")
            xs.append(np.load(x_path))
            ys.append(np.load(y_path))

        self.x = np.concatenate(xs, axis=0)
        self.y = np.concatenate(ys, axis=0).astype(np.int64)

        if len(self.x) != len(self.y):
            raise RuntimeError(f"Length mismatch: x={len(self.x)} y={len(self.y)}")

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int):
        img = self.x[idx]
        # img expected float in [0,1]; convert to uint8 PIL
        img = (img * 255.0).clip(0, 255).astype(np.uint8)   # (64,64,3)
        pil = Image.fromarray(img, mode="RGB")
        if self.transform is not None:
            pil = self.transform(pil)
        return pil, int(self.y[idx])


# -------------------------
# Transforms
# -------------------------
def build_transforms(
    randaug: bool,
    randaug_n: int,
    randaug_m: int,
) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=TINY_IMAGENET_MEAN, std=TINY_IMAGENET_STD)

    train_ops: List[transforms.Transform] = [
        transforms.RandomCrop(64, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if randaug:
        train_ops.append(transforms.RandAugment(num_ops=randaug_n, magnitude=randaug_m))

    train_tf = transforms.Compose(train_ops + [transforms.ToTensor(), normalize])
    val_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, val_tf


# -------------------------
# Model
# -------------------------
def build_model(arch: str, num_classes: int, device: torch.device) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        model = models.resnet18(weights=None)
    elif arch == "resnet34":
        model = models.resnet34(weights=None)
    else:
        raise ValueError("Only resnet18/resnet34 supported.")

    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


# -------------------------
# Mixup / CutMix
# -------------------------
def rand_bbox(W: int, H: int, lam: float):
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = int(np.clip(cx - cut_w // 2, 0, W))
    x2 = int(np.clip(cx + cut_w // 2, 0, W))
    y1 = int(np.clip(cy - cut_h // 2, 0, H))
    y2 = int(np.clip(cy + cut_h // 2, 0, H))
    return x1, y1, x2, y2


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float,
    cutmix_alpha: float,
    prob: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if prob <= 0.0 or (mixup_alpha <= 0.0 and cutmix_alpha <= 0.0):
        return x, y, y, 1.0
    if np.random.rand() > prob:
        return x, y, y, 1.0

    use_cutmix = (cutmix_alpha > 0.0) and (mixup_alpha <= 0.0 or np.random.rand() < 0.5)

    if use_cutmix:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        rand_index = torch.randperm(x.size(0), device=x.device)
        y_a, y_b = y, y[rand_index]
        bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(3), x.size(2), lam)
        x[:, :, bby1:bby2, bbx1:bbx2] = x[rand_index, :, bby1:bby2, bbx1:bbx2]
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2) + 1e-9))
        return x, y_a, y_b, float(lam)

    lam = np.random.beta(mixup_alpha, mixup_alpha)
    rand_index = torch.randperm(x.size(0), device=x.device)
    y_a, y_b = y, y[rand_index]
    x = lam * x + (1.0 - lam) * x[rand_index]
    return x, y_a, y_b, float(lam)


# -------------------------
# EMA
# -------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def store(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.shadow[n].data)

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: Dict[str, torch.Tensor]):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(backup[n].data)


# -------------------------
# LR schedule
# -------------------------
def lr_factor(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    if total_epochs <= warmup_epochs:
        return 1.0
    t = (epoch - warmup_epochs) / float(total_epochs - warmup_epochs)
    return 0.5 * (1.0 + np.cos(np.pi * t))


# -------------------------
# Train / Eval
# -------------------------
@dataclass
class Meter:
    loss_sum: float = 0.0
    correct: int = 0
    total: int = 0

    def update(self, loss: float, preds: torch.Tensor, y: torch.Tensor):
        bs = y.size(0)
        self.loss_sum += loss * bs
        self.correct += int((preds == y).sum().item())
        self.total += int(bs)

    @property
    def loss(self) -> float:
        return self.loss_sum / max(1, self.total)

    @property
    def acc(self) -> float:
        return 100.0 * self.correct / max(1, self.total)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler],
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
    ema: Optional[EMA],
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    m = Meter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x, y_a, y_b, lam = apply_mixup_cutmix(x, y, mixup_alpha, cutmix_alpha, mix_prob)

        optimizer.zero_grad(set_to_none=True)

        use_amp = (scaler is not None) and (device.type == "cuda")
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(x)
            if lam == 1.0:
                loss = criterion(logits, y_a)
            else:
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)

        if use_amp:
            assert scaler is not None
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        preds = logits.argmax(dim=1)
        m.update(float(loss.item()), preds, y)

    return m.loss, m.acc


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    m = Meter()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        m.update(float(loss.item()), preds, y)
    return m.loss, m.acc


# -------------------------
# Save
# -------------------------
def save_ckpt(path: str, model_state: Dict[str, torch.Tensor], arch: str, val_acc: float, seed: int):
    obj = {
        "model_state": model_state,
        "arch": arch,
        "dataset": "tinyimagenet",
        "num_classes": TINY_NUM_CLASSES,
        "val_acc": float(val_acc),
        "seed": int(seed),
        "source": "processed_npy",
    }
    torch.save(obj, path)


# -------------------------
# Main
# -------------------------
def main():
    p = argparse.ArgumentParser("Train TinyImageNet teacher(s) from processed .npy.")
    p.add_argument("--data_root", type=str, required=True,
                   help="Path to TINYIMG folder containing processed/ (e.g. $HOME/datasets/TINYIMG)")
    p.add_argument("--arch", type=str, default="resnet34", choices=["resnet18", "resnet34"])
    p.add_argument("--num_teachers", type=int, default=1)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--save_dir", type=str, default="./teacher_checkpoints")

    p.add_argument("--randaug", action="store_true")
    p.add_argument("--randaug_n", type=int, default=2)
    p.add_argument("--randaug_m", type=int, default=9)

    p.add_argument("--mixup_alpha", type=float, default=0.2)
    p.add_argument("--cutmix_alpha", type=float, default=1.0)
    p.add_argument("--mix_prob", type=float, default=0.5)

    p.add_argument("--ema", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.999)

    p.add_argument("--amp", action="store_true")
    p.add_argument("--grad_clip", type=float, default=0.0)

    args = p.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    root = Path(args.data_root)
    if not (root / "processed").exists():
        raise FileNotFoundError(f"Expected processed/ at: {root/'processed'}")

    device = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    train_tf, val_tf = build_transforms(args.randaug, args.randaug_n, args.randaug_m)

    # Datasets from processed npy
    train_ds = TinyImgProcessed(root=root, split="train", transform=train_tf)
    val_ds = TinyImgProcessed(root=root, split="val", transform=val_tf)

    def make_loader(ds, shuffle: bool, seed: int):
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=g,
            persistent_workers=(args.num_workers > 0),
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))

    global_best = -1.0
    global_best_path = None
    global_best_idx = None

    for k in range(int(args.num_teachers)):
        teacher_seed = int(args.seed) + k
        print("=" * 90)
        print(f"Training teacher {k+1}/{args.num_teachers} (seed={teacher_seed})")
        set_seed(teacher_seed)

        train_loader = make_loader(train_ds, shuffle=True, seed=teacher_seed)
        val_loader = make_loader(val_ds, shuffle=False, seed=teacher_seed)

        model = build_model(args.arch, TINY_NUM_CLASSES, device)
        optimizer = optim.SGD(
            model.parameters(),
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            nesterov=True,
        )

        ema = EMA(model, decay=float(args.ema_decay)) if args.ema else None
        scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

        best_val = -1.0
        best_epoch = -1
        best_state = None

        for epoch in range(int(args.epochs)):
            base_lr = float(args.lr) * lr_factor(epoch, int(args.epochs), int(args.warmup_epochs))
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr

            tr_loss, tr_acc = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                scaler=scaler,
                mixup_alpha=float(args.mixup_alpha),
                cutmix_alpha=float(args.cutmix_alpha),
                mix_prob=float(args.mix_prob),
                ema=ema,
                grad_clip=float(args.grad_clip),
            )

            if ema is not None:
                backup = ema.store(model)
                ema.copy_to(model)
                va_loss, va_acc = evaluate(model, val_loader, criterion, device)
                ema.restore(model, backup)
            else:
                va_loss, va_acc = evaluate(model, val_loader, criterion, device)

            print(
                f"[T{k}][{epoch+1:03d}/{int(args.epochs)}] lr={base_lr:.5f} "
                f"train_loss={tr_loss:.3f} train_acc={tr_acc:.2f}% | "
                f"val_loss={va_loss:.3f} val_acc={va_acc:.2f}%"
            )

            if va_acc > best_val:
                best_val = va_acc
                best_epoch = epoch + 1
                best_state = {kk: vv.detach().cpu() for kk, vv in model.state_dict().items()}

        ckpt_path = os.path.join(args.save_dir, f"tinyimg_processed_{args.arch}_teacher{k}_best_{best_val:.2f}.pth")
        save_ckpt(ckpt_path, best_state, arch=args.arch, val_acc=float(best_val), seed=teacher_seed)
        print(f"Saved teacher {k} best val_acc={best_val:.2f}% @ epoch {best_epoch} -> {ckpt_path}")

        if best_val > global_best:
            global_best = best_val
            global_best_path = ckpt_path
            global_best_idx = k

    print("=" * 90)
    print(f"GLOBAL BEST TEACHER: index={global_best_idx} val_acc={global_best:.2f}%")
    print(f"Checkpoint: {global_best_path}")


if __name__ == "__main__":
    main()
