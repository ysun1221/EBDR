#!/usr/bin/env python3
# train_teacher_imagenetr_vit_weights_only.py
#
# Trains an ImageNet-R ViT teacher and saves WEIGHTS-ONLY checkpoints.
#
# IMPORTANT CHANGE:
#   Forces ImageFolder class-id order to match Mammoth's seq-imagenet-r YAML targets
#   (mammoth/datasets/imagenet_r_utils/imagenet-r_train.yaml), so teacher logits align
#   with Mammoth label indices 0..199.
#
# Saved checkpoints:
#   - last_<save_name>  (overwritten each epoch)
#   - best_<save_name>  (overwritten on best val top-1)
#
# Checkpoint format:
#   {"model": model.state_dict()}
#
# Dataset expected layout (ImageFolder):
#   {data_dir}/train/<wnid>/*.jpg
#   {data_dir}/val/<wnid>/*.jpg
#
# Mammoth YAML expected:
#   {mammoth_root}/mammoth/datasets/imagenet_r_utils/imagenet-r_train.yaml
#   {mammoth_root}/mammoth/datasets/imagenet_r_utils/imagenet-r_test.yaml

import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms.functional import InterpolationMode

import timm
import yaml

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)


@dataclass
class AverageMeter:
    sum: float = 0.0
    cnt: int = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += float(val) * int(n)
        self.cnt += int(n)

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.cnt)


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item() * 100.0


def build_param_groups_weight_decay(
    model: nn.Module,
    weight_decay: float,
    no_weight_decay_list=(),
):
    """
    AdamW param groups:
      - apply WD to most params
      - exclude: names in no_weight_decay_list (ViT pos_embed/cls_token/etc), biases, 1D params (norm scales)
    """
    no_wd = set(no_weight_decay_list) if no_weight_decay_list else set()
    decay_params, no_decay_params = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in no_wd or name.endswith(".bias") or p.ndim == 1:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_transforms(
    train: bool,
    img_size: int,
    randaugment: bool,
    random_erase: float,
) -> transforms.Compose:
    mean, std = _IMAGENET_MEAN, _IMAGENET_STD

    if train:
        tf = [
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.6, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
        if randaugment:
            tf.append(transforms.RandAugment(num_ops=2, magnitude=9))

        tf.append(transforms.ToTensor())
        if random_erase and float(random_erase) > 0:
            tf.append(transforms.RandomErasing(p=float(random_erase)))
        tf.append(transforms.Normalize(mean, std))
        return transforms.Compose(tf)

    # Eval
    return transforms.Compose([
        transforms.Resize(img_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _read_mammoth_yaml(yaml_path: str) -> Dict[str, List]:
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Missing Mammoth YAML: {yaml_path}")
    with open(yaml_path, "r") as f:
        d = yaml.load(f, Loader=yaml.Loader)
    if "data" not in d or "targets" not in d:
        raise RuntimeError(f"YAML missing keys 'data'/'targets': {yaml_path}")
    if len(d["data"]) != len(d["targets"]):
        raise RuntimeError(f"YAML data/targets length mismatch: {yaml_path}")
    return d


def build_imagenetr_class_order_from_mammoth_yaml(mammoth_root: str) -> List[str]:
    """
    Returns a list of WNID folder names such that:
      desired_classes[target_id] = wnid

    This makes ImageFolder label ids match Mammoth seq-imagenet-r targets.
    """
    yaml_path = os.path.join(
        os.path.abspath(mammoth_root),
        "mammoth",
        "datasets",
        "imagenet_r_utils",
        "imagenet-r_train.yaml",
    )
    d = _read_mammoth_yaml(yaml_path)

    wnid_to_target: Dict[str, int] = {}
    targets = d["targets"]
    paths = d["data"]

    for p, t in zip(paths, targets):
        # YAML paths look like ".../imagenet-r/<wnid>/<file>.jpg"
        wnid = os.path.normpath(str(p)).split(os.sep)[-2]
        t = int(t)
        if wnid not in wnid_to_target:
            wnid_to_target[wnid] = t

    uniq_targets = sorted(set(wnid_to_target.values()))
    if len(uniq_targets) != 200:
        raise RuntimeError(f"Expected 200 classes from YAML, got {len(uniq_targets)}. Check YAML.")

    max_t = max(uniq_targets)
    if max_t != 199 or min(uniq_targets) != 0:
        raise RuntimeError(f"Expected targets in [0,199], got min={min(uniq_targets)} max={max_t}")

    target_to_wnid: List[Optional[str]] = [None] * 200
    for wnid, t in wnid_to_target.items():
        if target_to_wnid[t] is None:
            target_to_wnid[t] = wnid

    if any(x is None for x in target_to_wnid):
        missing = [i for i, x in enumerate(target_to_wnid) if x is None]
        raise RuntimeError(f"Could not build full target->wnid list. Missing ids: {missing[:10]}...")

    return [str(x) for x in target_to_wnid]


def rewire_imagefolder_to_class_order(imgfolder: datasets.ImageFolder, desired_classes: List[str]) -> None:
    """
    Mutates an ImageFolder in-place so that:
      - classes are exactly desired_classes
      - class_to_idx maps desired_classes[i] -> i
      - samples/targets are remapped accordingly by folder name
    """
    desired_classes = list(desired_classes)
    imgfolder.classes = desired_classes
    imgfolder.class_to_idx = {c: i for i, c in enumerate(desired_classes)}

    new_samples = []
    for path, _old_idx in imgfolder.samples:
        wnid = os.path.normpath(path).split(os.sep)[-2]
        if wnid not in imgfolder.class_to_idx:
            raise RuntimeError(f"Found wnid not in desired class list: {wnid} (path={path})")
        new_idx = imgfolder.class_to_idx[wnid]
        new_samples.append((path, new_idx))

    imgfolder.samples = new_samples
    imgfolder.targets = [s[1] for s in new_samples]


def create_loaders_imagenetr(
    data_dir: str,
    img_size: int,
    batch_size: int,
    workers: int,
    randaugment: bool,
    random_erase: float,
    seed: int,
    mammoth_root: str,
) -> Tuple[DataLoader, DataLoader, int]:
    train_tf = build_transforms(True, img_size, randaugment, random_erase)
    val_tf = build_transforms(False, img_size, False, 0.0)

    train_root = os.path.join(data_dir, "train")
    val_root = os.path.join(data_dir, "val")

    if not os.path.isdir(train_root):
        raise FileNotFoundError(f"Missing train folder: {train_root}")
    if not os.path.isdir(val_root):
        raise FileNotFoundError(f"Missing val folder: {val_root}")

    train_set = datasets.ImageFolder(root=train_root, transform=train_tf)
    val_set = datasets.ImageFolder(root=val_root, transform=val_tf)

    # --- FORCE class order to match Mammoth YAML targets (0..199) ---
    desired_classes = build_imagenetr_class_order_from_mammoth_yaml(mammoth_root=mammoth_root)
    rewire_imagefolder_to_class_order(train_set, desired_classes)
    rewire_imagefolder_to_class_order(val_set, desired_classes)

    # Sanity: ensure consistent
    if train_set.classes != val_set.classes:
        raise RuntimeError("After rewiring, train/val classes still mismatch (should not happen).")

    num_classes = len(train_set.classes)
    if num_classes != 200:
        raise RuntimeError(f"Expected 200 classes, got {num_classes}")

    g = torch.Generator()
    g.manual_seed(int(seed))

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        worker_init_fn=seed_worker,
    )
    return train_loader, val_loader, num_classes


def cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class StepLRScheduler:
    def __init__(self, optimizer, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.step_idx = 0

    def step(self):
        lr = cosine_lr(self.step_idx, self.total_steps, self.base_lr, self.min_lr, self.warmup_steps)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        self.step_idx += 1


def save_weights_only(path: str, model: nn.Module, fp16: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = model.state_dict()
    if fp16:
        sd = {k: v.half() for k, v in sd.items()}
    torch.save({"model": sd}, path)


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--dataset", type=str, default="imagenet-r", help="Used only for save_name prefix.")

    ap.add_argument("--data_dir", type=str, default="./data/imagenet-r")
    ap.add_argument("--mammoth_root", type=str, default=".", help="Path that contains ./mammoth/datasets/imagenet_r_utils/*.yaml")
    ap.add_argument("--output_dir", type=str, default="./teacher_checkpoints")

    ap.add_argument("--model", type=str, default="vit_base_patch16_224")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--pretrained", type=int, default=0, help="If 1, timm may download pretrained weights.")

    ap.add_argument(
        "--save_name",
        type=str,
        default="",
        help="If empty, auto-sets to '{dataset}_{model}.pth'.",
    )

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_epochs", type=int, default=10)

    ap.add_argument("--randaugment", type=int, default=1)
    ap.add_argument("--random_erase", type=float, default=0.0)

    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--amp", type=int, default=1)

    ap.add_argument("--save_fp16", type=int, default=0, help="Save weights as fp16 to reduce size further.")

    args = ap.parse_args()

    dataset_tag = str(args.dataset).strip() or "imagenet-r"
    if not args.save_name:
        args.save_name = f"{dataset_tag}_{args.model}.pth"

    seed_everything(int(args.seed))
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    print("Using device:", device)
    print(f"DatasetTag={dataset_tag} model={args.model} img_size={args.img_size} norm=imagenet")
    print(f"MammothRoot={os.path.abspath(args.mammoth_root)} (for YAML label mapping)")

    train_loader, val_loader, num_classes = create_loaders_imagenetr(
        data_dir=str(args.data_dir),
        img_size=int(args.img_size),
        batch_size=int(args.batch_size),
        workers=int(args.workers),
        randaugment=bool(args.randaugment),
        random_erase=float(args.random_erase),
        seed=int(args.seed),
        mammoth_root=str(args.mammoth_root),
    )
    print(f"ImageNet-R num_classes={num_classes} (forced to Mammoth YAML order)")

    model = timm.create_model(
        args.model,
        pretrained=bool(args.pretrained),
        num_classes=int(num_classes),
        img_size=int(args.img_size),
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))

    no_wd = model.no_weight_decay() if hasattr(model, "no_weight_decay") else ()
    param_groups = build_param_groups_weight_decay(model, float(args.weight_decay), no_weight_decay_list=no_wd)
    optimizer = torch.optim.AdamW(param_groups, lr=float(args.lr))

    total_steps = int(args.epochs) * len(train_loader)
    warmup_steps = int(args.warmup_epochs) * len(train_loader)
    lr_scheduler = StepLRScheduler(optimizer, float(args.lr), float(args.min_lr), warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(bool(args.amp) and device.type == "cuda"))

    os.makedirs(args.output_dir, exist_ok=True)
    last_path = os.path.join(args.output_dir, "last_" + args.save_name)
    best_path = os.path.join(args.output_dir, "best_" + args.save_name)

    best_top1 = 0.0

    for epoch in range(int(args.epochs)):
        model.train()
        loss_meter = AverageMeter()
        top1_meter = AverageMeter()
        t0 = time.time()

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            lr_scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            if args.grad_clip and float(args.grad_clip) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), n=x.size(0))
            top1_meter.update(accuracy_top1(logits.detach(), y), n=x.size(0))

        # Eval
        model.eval()
        val_loss = AverageMeter()
        val_top1 = AverageMeter()
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    logits = model(x)
                    loss = criterion(logits, y)
                val_loss.update(loss.item(), n=x.size(0))
                val_top1.update(accuracy_top1(logits, y), n=x.size(0))

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{int(args.epochs)-1:03d} | "
            f"lr {lr_now:.3e} | "
            f"train_loss {loss_meter.avg:.4f} train_top1 {top1_meter.avg:.2f} | "
            f"val_loss {val_loss.avg:.4f} val_top1 {val_top1.avg:.2f} | "
            f"time {dt/60:.2f} min"
        )

        save_weights_only(last_path, model, fp16=bool(args.save_fp16))

        if val_top1.avg > best_top1:
            best_top1 = float(val_top1.avg)
            save_weights_only(best_path, model, fp16=bool(args.save_fp16))
            print(f"  -> New best: {best_top1:.2f}. Saved to {best_path}")

    print("Done. Best val top-1:", best_top1)
    print("Best ckpt:", best_path)
    print("Last ckpt:", last_path)


if __name__ == "__main__":
    main()
