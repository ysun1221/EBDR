# train_teachers.py
import argparse
import os
import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_dataloaders(
    dataset_name: str,
    data_root: str,
    batch_size: int,
    num_workers: int,
    val_ratio: float = 0.1,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Returns train_loader, val_loader, num_classes.

    We split the original *training* data into train/val so the test set
    stays untouched for final CL evaluation if you want.
    """
    if dataset_name.lower() == "cifar100":
        ds_class = datasets.CIFAR100
        num_classes = 100
    elif dataset_name.lower() == "cifar10":
        ds_class = datasets.CIFAR10
        num_classes = 10
    else:
        raise ValueError("dataset_name must be 'cifar100' or 'cifar10'")

    normalize = transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408] if num_classes == 100 else [0.4914, 0.4822, 0.4465],
        std=[0.2675, 0.2565, 0.2761] if num_classes == 100 else [0.2470, 0.2435, 0.2616],
    )

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            normalize,
        ]
    )

    full_train = ds_class(root=data_root, train=True, download=True, transform=train_transform)

    n_total = len(full_train)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    train_set, val_set_raw = random_split(full_train, [n_train, n_val])

    val_set_raw.dataset = ds_class(
        root=data_root, train=True, download=False, transform=val_transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set_raw,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, num_classes


def build_model(arch: str, num_classes: int, device: torch.device) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        model = models.resnet18(weights=None)
    elif arch == "resnet34":
        model = models.resnet34(weights=None)
    else:
        raise ValueError("Only resnet18 / resnet34 implemented here")

    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity()

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model.to(device)



def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        _, preds = logits.max(1)
        total += y.size(0)
        correct += preds.eq(y).sum().item()

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        _, preds = logits.max(1)
        total += y.size(0)
        correct += preds.eq(y).sum().item()

    return running_loss / total, 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train K teacher models offline.")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar10", "cifar100"])
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--arch", type=str, default="resnet18")
    parser.add_argument("--num_teachers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="./teacher_checkpoints")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Preparing data...")
    train_loader, val_loader, num_classes = get_dataloaders(
        args.dataset, args.data_root, args.batch_size, args.num_workers, args.val_ratio
    )

    global_best_acc = -1.0
    global_best_path = None
    global_best_idx = None

    for k in range(args.num_teachers):
        teacher_seed = args.seed + k
        print("=" * 80)
        print(f"Training teacher {k+1}/{args.num_teachers} with seed {teacher_seed}")
        set_seed(teacher_seed)

        model = build_model(args.arch, num_classes, device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )

        best_val_acc = -1.0
        best_state_dict = None

        for epoch in range(args.epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            print(
                f"[Teacher {k}][Epoch {epoch+1:03d}/{args.epochs}] "
                f"train_loss={train_loss:.3f} train_acc={train_acc:.2f}% | "
                f"val_loss={val_loss:.3f} val_acc={val_acc:.2f}%"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state_dict = model.state_dict()

        ckpt_path = os.path.join(
            args.save_dir,
            f"{args.dataset}_{args.arch}_teacher{k}_best_{best_val_acc:.2f}.pth",
        )
        torch.save(
            {
                "model_state": best_state_dict,
                "arch": args.arch,
                "dataset": args.dataset,
                "num_classes": num_classes,
                "val_acc": best_val_acc,
                "seed": teacher_seed,
            },
            ckpt_path,
        )
        print(f"Saved best checkpoint for teacher {k} with val_acc={best_val_acc:.2f}% at {ckpt_path}")

        if best_val_acc > global_best_acc:
            global_best_acc = best_val_acc
            global_best_path = ckpt_path
            global_best_idx = k

    print("=" * 80)
    print(
        f"GLOBAL BEST TEACHER: index {global_best_idx} with val_acc={global_best_acc:.2f}%\n"
        f"Checkpoint path: {global_best_path}"
    )
    print("Freeze this model and use it as the fixed teacher for all CL tasks.")


if __name__ == "__main__":
    main()
