# scripts/rded_upper_bound_cifar100.py
from __future__ import annotations
import os
import sys
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------------------------------------------------------------------
# Make sure we can import your RDED adapter
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # .../RDED_CL/RDED_CL
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cl_utils.rded_adapter import RDEDDistiller  # type: ignore


# ---------------------------------------------------------------------
# Simple Conv-3 style CNN (similar to paper's Conv-3 backbone)
# ---------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------
# Training / evaluation helpers
# ---------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        out = model(x)
        loss = criterion(out, y)

        total_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, total_correct / total


# ---------------------------------------------------------------------
# Main: upper-bound test for RDED on CIFAR-100
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Upper-bound test: train only on RDED prototypes, "
                    "evaluate on real CIFAR-100 test set."
    )
    parser.add_argument("--per_class", type=int, default=10,
                        help="IPC: synthetic images per class (e.g. 10 or 50).")
    parser.add_argument("--rded_iters", type=int, default=1000,
                        help="RDED optimization iters.")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Training epochs on distilled data.")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for training on distilled data.")
    parser.add_argument("--data_root", type=str,
                        default=str(PROJECT_ROOT / "data"),
                        help="Where to download/load CIFAR-100.")
    parser.add_argument("--rded_root", type=str, default="",
                        help="RDED root (defaults to $RDED_ROOT or PROJECT_ROOT/..).")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 100

    # ----- resolve RDED root -----
    if args.rded_root:
        rded_root = Path(args.rded_root).resolve()
    else:
        env_root = os.environ.get("RDED_ROOT", "")
        if env_root:
            rded_root = Path(env_root).resolve()
        else:
            # Default: parent of PROJECT_ROOT, i.e. .../RDED_CL
            rded_root = PROJECT_ROOT.parent.resolve()

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"[INFO] RDED_ROOT    = {rded_root}")

    # ----- load REAL CIFAR-100 train/test -----
    transform = transforms.ToTensor()

    train_set = datasets.CIFAR100(
        root=args.data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_set = datasets.CIFAR100(
        root=args.data_root,
        train=False,
        download=True,
        transform=transform,
    )

    print(f"[INFO] Train set size: {len(train_set)}, Test set size: {len(test_set)}")

    # ----- run RDED on real train set -----
    rded_cfg = dict(
        iters=args.rded_iters,
        lr=0.1,
        augment=True,
        seed=1,
        gather_bs=256,
        gather_workers=4,
        # IMPORTANT: no gather_limit -> RDED sees all 50k images
        # "gather_limit" can be added here if you want to debug speed.
    )

    distiller = RDEDDistiller(
        cfg=rded_cfg,
        rded_root=str(rded_root),
        main_py_rel="scripts/rded_bridge.py",
        backend=None,
    )

    print(f"[INFO] Running RDED distillation with per_class={args.per_class} ...")
    synth_ds = distiller.distill(train_set, per_class=args.per_class, device=str(device))

    print(
        f"[INFO] Distilled dataset size: {len(synth_ds)} "
        f"(expected ≈ {args.per_class * num_classes})"
    )

    synth_loader = DataLoader(
        synth_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=256,
        shuffle=False,
        num_workers=4,
    )

    # ----- create model, train ONLY on distilled data -----
    model = SimpleCNN(num_classes=num_classes).to(device)
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
    )

    best_test_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, synth_loader, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, device)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        print(
            f"[EPOCH {epoch:03d}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc*100:.2f}% | "
            f"test_loss={test_loss:.4f}, test_acc={test_acc*100:.2f}% "
            f"(best={best_test_acc*100:.2f}%)"
        )

    print(f"[FINAL] Best test accuracy over {args.epochs} epochs: {best_test_acc*100:.2f}%")


if __name__ == "__main__":
    main()
