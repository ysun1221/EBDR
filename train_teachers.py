# train_teachers.py
# Train strong CIFAR-10/100 teacher(s) for RDED.
# - Deterministic train/val split
# - Optional "final_full_train" to retrain best teacher on ALL training data (recommended)
# - Label smoothing, (optional) RandAugment, Mixup/CutMix, EMA (optional), warmup + cosine LR
# - Saves checkpoints in the format your RDED expects: {"model_state": ..., "arch": ..., ...}

import argparse
import os
import random
import sys
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# CIFAR stats
# -------------------------
def cifar_stats(dataset_name: str):
    name = dataset_name.lower()
    if name == "cifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        num_classes = 100
    elif name == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        num_classes = 10
    else:
        raise ValueError("dataset must be cifar10 or cifar100")
    return mean, std, num_classes


def rded_stats():
    # ImageNet normalization used by the upstream RDED validation code
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return mean, std


# -------------------------
# Model
# -------------------------
def build_model(arch: str, num_classes: int, device: torch.device) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        model = models.resnet18(weights=None)
    elif arch == "resnet34":
        model = models.resnet34(weights=None)
    elif arch == "resnet18_modified":
        model = models.resnet18(weights=None)
    elif arch == "resnet101_modified":
        model = models.resnet101(weights=None)
    else:
        raise ValueError("Only resnet18/resnet34/resnet18_modified/resnet101_modified supported to match RDED.")

    # Apply CIFAR stem only for modified variants; keep default stem for resnet18/34 to mirror official weights.
    if arch in {"resnet18_modified", "resnet101_modified"}:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


# -------------------------
# Augmentations
# -------------------------
def build_transforms(dataset_name: str, use_randaug: bool, randaug_n: int, randaug_m: int, use_rded_norm: bool):
    if use_rded_norm:
        mean, std = rded_stats()
    else:
        mean, std, _ = cifar_stats(dataset_name)
    normalize = transforms.Normalize(mean=mean, std=std)

    aug_list = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if use_randaug:
        # RandAugment is available in torchvision.transforms
        aug_list.append(transforms.RandAugment(num_ops=randaug_n, magnitude=randaug_m))

    train_tf = transforms.Compose(aug_list + [transforms.ToTensor(), normalize])
    val_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, val_tf


# -------------------------
# Dataset wrappers: keep split indices stable, swap transforms cleanly
# -------------------------
class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, indices, transform):
        self.base = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.base[self.indices[i]]  # base returns PIL (if transform=None) or raw
        # base_dataset below uses transform=None so x is PIL
        x = self.transform(x)
        return x, y


def make_dataloaders(
    dataset_name: str,
    data_root: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    val_ratio: float,
    use_randaug: bool,
    randaug_n: int,
    randaug_m: int,
    use_rded_norm: bool,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, int, Dict[str, Any]]:
    mean, std, num_classes = cifar_stats(dataset_name)

    # base dataset with transform=None so we can apply different transforms per split
    ds_class = datasets.CIFAR100 if dataset_name.lower() == "cifar100" else datasets.CIFAR10
    base = ds_class(root=data_root, train=True, download=True, transform=None)

    n_total = len(base)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    # Deterministic split ONCE
    g = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(range(n_total), [n_train, n_val], generator=g)
    train_idx = list(train_subset)
    val_idx = list(val_subset)

    train_tf, val_tf = build_transforms(dataset_name, use_randaug, randaug_n, randaug_m, use_rded_norm)
    train_ds = TransformSubset(base, train_idx, train_tf)
    val_ds = TransformSubset(base, val_idx, val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )

    info = {
        "num_classes": num_classes,
        "mean": mean,
        "std": std,
        "n_train": n_train,
        "n_val": n_val,
    }
    return train_loader, val_loader, num_classes, info


# -------------------------
# Mixup / Cutmix (optional)
# -------------------------
def rand_bbox(W: int, H: int, lam: float):
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    return x1, y1, x2, y2


def apply_mixup_cutmix(x, y, mixup_alpha: float, cutmix_alpha: float, prob: float):
    # returns x, y_a, y_b, lam (for criterion blending)
    if prob <= 0:
        return x, y, y, 1.0

    r = np.random.rand()
    if r > prob:
        return x, y, y, 1.0

    use_cutmix = (cutmix_alpha > 0) and (mixup_alpha <= 0 or np.random.rand() < 0.5)
    if use_cutmix:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        rand_index = torch.randperm(x.size(0), device=x.device)
        y_a = y
        y_b = y[rand_index]
        bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(3), x.size(2), lam)
        x[:, :, bby1:bby2, bbx1:bbx2] = x[rand_index, :, bby1:bby2, bbx1:bbx2]
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
        return x, y_a, y_b, float(lam)
    else:
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        rand_index = torch.randperm(x.size(0), device=x.device)
        y_a = y
        y_b = y[rand_index]
        x = lam * x + (1 - lam) * x[rand_index]
        return x, y_a, y_b, float(lam)


# -------------------------
# EMA (optional)
# -------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert name in self.shadow
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.shadow[name])

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        self.shadow = sd["shadow"]


# -------------------------
# Train / Eval
# -------------------------
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == y).float().mean().item() * 100.0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
    ema: Optional[EMA],
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Mixup/Cutmix
        x, y_a, y_b, lam = apply_mixup_cutmix(x, y, mixup_alpha, cutmix_alpha, mix_prob)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)

        if lam == 1.0:
            loss = criterion(logits, y_a)
            acc = accuracy_from_logits(logits, y_a)
            total_correct += int(acc / 100.0 * y_a.size(0))
        else:
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            # for reporting, count accuracy vs y (not perfect, but fine)
            acc = accuracy_from_logits(logits, y)
            total_correct += int(acc / 100.0 * y.size(0))

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total += bs

    return total_loss / max(1, total), 100.0 * total_correct / max(1, total)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((preds == y).sum().item())
        total += bs

    return total_loss / max(1, total), 100.0 * total_correct / max(1, total)


# -------------------------
# Warmup + Cosine LR
# -------------------------
def make_lr_lambda(total_epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        # cosine from 1.0 down to 0.0
        t = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * t))
    return lr_lambda


def save_ckpt(
    path: str,
    obj: Dict[str, Any],
):
    torch.save(obj, path)


def save_pretrain_for_rded(path: str, model_state: Dict[str, torch.Tensor]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model_state}, path)


def main():
    parser = argparse.ArgumentParser("Train strong teacher model(s) for RDED on CIFAR-10/100.")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar10", "cifar100"])
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet34", "resnet18_modified", "resnet101_modified"])
    parser.add_argument("--num_teachers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="./teacher_checkpoints")

    # Aug upgrades
    parser.add_argument("--randaug", action="store_true", help="Enable RandAugment (usually helps CIFAR100).")
    parser.add_argument("--randaug_n", type=int, default=2)
    parser.add_argument("--randaug_m", type=int, default=9)

    # Mixup/CutMix upgrades
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--cutmix_alpha", type=float, default=1.0)
    parser.add_argument("--mix_prob", type=float, default=0.5, help="Probability to apply mixup/cutmix per batch.")

    # EMA upgrades
    parser.add_argument("--ema", action="store_true", help="Enable EMA of weights for evaluation.")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--rded_norm", action="store_true", help="Use ImageNet mean/std to match RDED validation normalization.")

    # Final retrain on full train set (recommended)
    parser.add_argument(
        "--final_full_train",
        action="store_true",
        help="After selecting best teacher (by val), retrain a final teacher on ALL training data and save it.",
    )

    # Safety/quality
    parser.add_argument("--grad_clip", type=float, default=0.0)

    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    # One deterministic split shared across teachers
    train_loader, val_loader, num_classes, info = make_dataloaders(
        dataset_name=args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        val_ratio=args.val_ratio,
        use_randaug=args.randaug,
        randaug_n=args.randaug_n,
        randaug_m=args.randaug_m,
        use_rded_norm=bool(args.rded_norm),
        pin_memory=True,
    )
    print(f"Data split: train={info['n_train']} val={info['n_val']} num_classes={num_classes}")

    pretrain_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RDED", "data", "pretrain_models")
    os.makedirs(pretrain_dir, exist_ok=True)

    global_best_acc = -1.0
    global_best_path = None
    global_best_idx = None
    global_best_state = None

    for k in range(args.num_teachers):
        teacher_seed = args.seed + k
        print("=" * 80)
        print(f"Training teacher {k+1}/{args.num_teachers} seed={teacher_seed}")
        set_seed(teacher_seed)

        model = build_model(args.arch, num_classes, device)
        criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))

        optimizer = optim.SGD(
            model.parameters(),
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            nesterov=True,
        )
        lr_lambda = make_lr_lambda(total_epochs=int(args.epochs), warmup_epochs=int(args.warmup_epochs))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        ema = EMA(model, decay=float(args.ema_decay)) if args.ema else None

        best_val_acc = -1.0
        best_state = None
        best_epoch = -1

        for epoch in range(int(args.epochs)):
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device,
                mixup_alpha=float(args.mixup_alpha),
                cutmix_alpha=float(args.cutmix_alpha),
                mix_prob=float(args.mix_prob),
                ema=ema,
                grad_clip=float(args.grad_clip),
            )

            # Evaluate either raw model or EMA-smoothed model
            if ema is not None:
                # copy model to eval state without destroying training weights:
                eval_model = build_model(args.arch, num_classes, device)
                eval_model.load_state_dict(model.state_dict())
                ema.apply_to(eval_model)
                va_loss, va_acc = evaluate(eval_model, val_loader, criterion, device)
                del eval_model
            else:
                va_loss, va_acc = evaluate(model, val_loader, criterion, device)

            scheduler.step()

            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[T{k}][{epoch+1:03d}/{int(args.epochs)}] "
                f"lr={lr_now:.5f} train_loss={tr_loss:.3f} train_acc={tr_acc:.2f}% | "
                f"val_loss={va_loss:.3f} val_acc={va_acc:.2f}%"
            )

            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_epoch = epoch + 1
                # Save *raw* model weights; EMA improves eval, but you want a real state_dict
                best_state = {kk: vv.detach().cpu() for kk, vv in model.state_dict().items()}

        meta_path = os.path.join(
            args.save_dir,
            f"{args.dataset}_{args.arch}_teacher{k}_meta.pth",
        )
        save_ckpt(
            meta_path,
            {
                "model_state": best_state,
                "arch": args.arch,
                "dataset": args.dataset,
                "num_classes": num_classes,
                "val_acc": float(best_val_acc),
                "seed": int(teacher_seed),
                "best_epoch": int(best_epoch),
                "train_size": int(info["n_train"]),
                "val_size": int(info["n_val"]),
                "label_smoothing": float(args.label_smoothing),
                "randaug": bool(args.randaug),
                "mixup_alpha": float(args.mixup_alpha),
                "cutmix_alpha": float(args.cutmix_alpha),
                "mix_prob": float(args.mix_prob),
                "ema": bool(args.ema),
                "ema_decay": float(args.ema_decay),
                "epochs": int(args.epochs),
                "warmup_epochs": int(args.warmup_epochs),
                "lr": float(args.lr),
                "weight_decay": float(args.weight_decay),
                "momentum": float(args.momentum),
            },
        )
        print(f"Saved teacher{k} metadata (val_acc={best_val_acc:.2f}%) -> {meta_path}")

        if best_val_acc > global_best_acc:
            global_best_acc = best_val_acc
            global_best_path = meta_path
            global_best_idx = k
            global_best_state = best_state

    print("=" * 80)
    print(f"GLOBAL BEST: teacher{global_best_idx} val_acc={global_best_acc:.2f}%")
    print(f"Best checkpoint: {global_best_path}")

    # Optional: retrain a final teacher on FULL training data (recommended for best teacher)
    if args.final_full_train and global_best_state is not None:
        print("=" * 80)
        print("Final full-train: retraining best teacher on ALL training data (no val split).")

        set_seed(int(args.seed) + 10_000 + int(global_best_idx))

        # full train loader with train transforms
        ds_class = datasets.CIFAR100 if args.dataset.lower() == "cifar100" else datasets.CIFAR10
        train_tf, _ = build_transforms(args.dataset, args.randaug, args.randaug_n, args.randaug_m, bool(args.rded_norm))
        full_train = ds_class(root=args.data_root, train=True, download=True, transform=train_tf)
        full_loader = DataLoader(
            full_train, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=False
        )

        model = build_model(args.arch, num_classes, device)
        # initialize from best weights for faster convergence
        model.load_state_dict({k: v.to(device) for k, v in global_best_state.items()}, strict=True)

        criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
        optimizer = optim.SGD(
            model.parameters(),
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            nesterov=True,
        )
        lr_lambda = make_lr_lambda(total_epochs=int(args.epochs), warmup_epochs=int(args.warmup_epochs))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        ema = EMA(model, decay=float(args.ema_decay)) if args.ema else None

        for epoch in range(int(args.epochs)):
            tr_loss, tr_acc = train_one_epoch(
                model, full_loader, optimizer, criterion, device,
                mixup_alpha=float(args.mixup_alpha),
                cutmix_alpha=float(args.cutmix_alpha),
                mix_prob=float(args.mix_prob),
                ema=ema,
                grad_clip=float(args.grad_clip),
            )
            scheduler.step()
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"[FULL][{epoch+1:03d}/{int(args.epochs)}] lr={lr_now:.5f} train_loss={tr_loss:.3f} train_acc={tr_acc:.2f}%")

        # Save final full-train checkpoint (no val_acc available)
        final_state = {kk: vv.detach().cpu() for kk, vv in model.state_dict().items()}
        final_pretrain_path = os.path.join(pretrain_dir, f"{args.dataset}_{args.arch}.pth")
        save_pretrain_for_rded(final_pretrain_path, final_state)

        final_meta_path = os.path.join(args.save_dir, f"{args.dataset}_{args.arch}_FINAL_FULLTRAIN_meta.pth")
        save_ckpt(
            final_meta_path,
            {
                "model_state": final_state,
                "arch": args.arch,
                "dataset": args.dataset,
                "num_classes": num_classes,
                "val_acc": float(global_best_acc),
                "seed": int(args.seed) + 10_000 + int(global_best_idx),
                "final_full_train": True,
            },
        )
        print(f"Saved FINAL full-train teacher for RDED -> {final_pretrain_path}")
        print(f"Metadata saved -> {final_meta_path}")
    else:
        if global_best_state is not None:
            pretrain_path = os.path.join(pretrain_dir, f"{args.dataset}_{args.arch}.pth")
            save_pretrain_for_rded(pretrain_path, global_best_state)
            print(f"Saved best teacher checkpoint for RDED -> {pretrain_path}")

    # Sanity test: load via official RDED loader
    cwd_old = os.getcwd()
    try:
        rded_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RDED")
        os.chdir(rded_root)
        sys.path.insert(0, rded_root)
        from synthesize.utils import load_model as rded_load_model

        model_test = rded_load_model(
            model_name=args.arch,
            dataset=args.dataset,
            pretrained=True,
            classes=list(range(num_classes)),
        )
        model_test.eval()
        dummy = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            out = model_test(dummy)
        print(f"[sanity] Loaded via RDED loader; output shape {tuple(out.shape)}")
    except Exception as e:
        print(f"[sanity] RDED load_model test failed: {e}")
    finally:
        os.chdir(cwd_old)


if __name__ == "__main__":
    main()
