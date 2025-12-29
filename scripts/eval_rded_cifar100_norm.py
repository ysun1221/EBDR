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

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cl_utils.rded_adapter import RDEDDistiller

CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD = (0.2675, 0.2565, 0.2761)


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


def make_train_transform(train_aug: int, tensor_input: bool = False):
    ops = []
    if train_aug:
        ops += [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
    if not tensor_input:
        ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(CIFAR_MEAN, CIFAR_STD))
    return transforms.Compose(ops)


def make_test_transform(tensor_input: bool = False):
    ops = []
    if not tensor_input:
        ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(CIFAR_MEAN, CIFAR_STD))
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
    uniq, cnt = torch.unique(y_cpu, return_counts=True)
    counts = {int(k): int(v) for k, v in zip(uniq, cnt)}
    print(f"[{name}] y: shape={tuple(y_cpu.shape)} dtype={y_cpu.dtype} per-class={counts}")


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
    elif arch == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, 100)
        model = m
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


def load_teacher(ckpt_path: str, arch: str, device: torch.device, num_classes: int = 100) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device)
    arch_ckpt = ckpt.get("arch", arch)
    num_classes_ckpt = int(ckpt.get("num_classes", num_classes))
    teacher = build_teacher(arch_ckpt, device=device, num_classes=num_classes_ckpt)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    teacher.load_state_dict(state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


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
        return xi, yi


def denorm_for_save(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    x_disp = x
    if x_disp.max() > 1.2 or x_disp.min() < -0.2 or (x_disp.max() > 1.0 or x_disp.min() < 0.0):
        x_disp = x_disp * std + mean
    return x_disp.clamp(0.0, 1.0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        pred = model(xb).argmax(dim=1)
        correct += int((pred == yb).sum())
        total += int(yb.numel())
    return 100.0 * correct / max(1, total)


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
    teacher: Optional[nn.Module] = None,
    kd_alpha: float = 0.0,
    kd_temp: float = 1.0,
) -> Tuple[float, float]:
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

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if teacher is not None and kd_alpha > 0:
                with torch.no_grad():
                    t_logits = teacher(xb)
                kd_loss = F.kl_div(
                    F.log_softmax(logits / kd_temp, dim=1),
                    F.softmax(t_logits / kd_temp, dim=1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * loss + kd_alpha * kd_loss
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
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--rded_root", type=str, required=True)
    ap.add_argument("--teacher_ckpt", type=str, default=None)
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
    ap.add_argument("--kd_teacher_arch", type=str, default="resnet34", choices=["resnet18", "resnet34"])
    ap.add_argument("--eval_teacher", type=int, default=0, choices=[0, 1])

    ap.add_argument("--run_random_baseline", type=int, default=0)

    args = ap.parse_args()

    device_str = args.device
    if device_str is None:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    set_seed(args.seed)

    print(f"Using device: {device}")

    train_raw = torchvision.datasets.CIFAR100(
        root=args.data_root,
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    test_ds = torchvision.datasets.CIFAR100(
        root=args.data_root,
        train=False,
        download=True,
        transform=make_test_transform(tensor_input=False),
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
    cfg = dict(
        iters=int(args.rded_iters),
        lr=float(args.rded_lr),
        augment=bool(args.rded_augment),
        seed=int(args.rded_seed) if args.rded_seed is not None else int(args.seed),
        gather_bs=int(args.rded_gather_bs),
        gather_workers=int(args.rded_gather_workers),
        factor=int(args.factor),
        num_crop=int(args.num_crop),
        mipc=int(args.mipc),
        full=False,  # force in-memory path for CIFAR
        debug=bool(args.debug),
    )
    if args.teacher_ckpt:
        cfg["teacher_ckpt"] = args.teacher_ckpt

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
    y_s = torch.tensor([int(synth_ds[i][1]) for i in range(len(synth_ds))], dtype=torch.long)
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
    save_image(grid[:64], out_dir / "distilled_grid.png", nrow=8)
    print(f"Saved distilled tensors and grid to {out_dir}")

    train_tf = make_train_transform(args.train_aug, tensor_input=True)
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    distilled_train_ds = TensorLabelDataset(x_s, y_s, transform=train_tf)

    epochs = int(args.epochs) if args.epochs is not None else (100 if args.arch == "resnet18" else 200)

    teacher_model = None
    use_soft = bool(args.use_soft_labels)
    if use_soft:
        if not args.teacher_ckpt:
            print("[warn] --use_soft_labels set but no --teacher_ckpt provided; disabling KD.")
            use_soft = False
        else:
            teacher_model = load_teacher(args.teacher_ckpt, arch=args.kd_teacher_arch, device=device, num_classes=100)
            if args.eval_teacher:
                teacher_acc = evaluate(teacher_model, test_loader, device)
                print(f"[teacher] Test acc: {teacher_acc:.2f}% (arch={args.kd_teacher_arch})")

    model = build_model(args.arch, device)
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
        teacher=teacher_model,
        kd_alpha=float(args.kd_alpha) if use_soft else 0.0,
        kd_temp=float(args.kd_temp),
    )
    print(f"[RDED] Test acc: {test_acc:.2f}% | Train acc: {train_acc:.2f}%")

    if args.run_random_baseline:
        xr, yr = sample_random_baseline(x_train, y_train, ipc=per_class, seed=args.seed + 123)
        print_stats("random_baseline", xr, yr)
        rand_ds = TensorLabelDataset(xr, yr, transform=train_tf)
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
            teacher=teacher_model if use_soft else None,
            kd_alpha=float(args.kd_alpha) if use_soft else 0.0,
            kd_temp=float(args.kd_temp),
        )
        print(f"[Random] Test acc: {rand_test_acc:.2f}% | Train acc: {rand_train_acc:.2f}%")
        print(f"Comparison: RDED={test_acc:.2f}% vs Random={rand_test_acc:.2f}%")


if __name__ == "__main__":
    main()
