# RDED/synthesize/api.py
from __future__ import annotations
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import (
    MultiRandomCrop,
    normalize,
    denormalize,
    selector,
    mix_images,
    load_model,
)


@torch.no_grad()
def distill_dataset(
    x: torch.Tensor,
    y: torch.Tensor,
    per_class: int,
    iters: int = 500,
    lr: float = 0.1,
    augment: bool = True,
    seed: int = 1,
    device: str = "cuda",
    teacher_ckpt: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Original-style RDED synthesis, but working directly on tensors.

    Inputs
    ------
    x : [N, C, H, W] float
        Real images (e.g., CIFAR-100) on *any* device.
    y : [N] long
        Class labels.
    per_class : int
        How many synthetic images to produce per class.
    iters, lr, augment, seed : kept for compatibility with the adapter.
        (Currently we only use `seed`.)
    device : str
        Device for the teacher model.
    teacher_ckpt : optional path to an offline-trained teacher checkpoint
        from your `train_teachers.py`.

    Returns
    -------
    x_s : [M, 3, H_out, W_out]
    y_s : [M]
        M ≈ per_class * (#classes present).
    """
    debug = bool(kwargs.get("debug", False))
    torch.manual_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    x = x.to(device)
    y = y.to(device)

    classes = torch.unique(y).tolist()
    num_classes = max(int(c) for c in classes) + 1

    dataset_name = "cifar100"

    if teacher_ckpt is not None:
        ckpt = torch.load(teacher_ckpt, map_location=device)

        arch = ckpt.get("arch", "resnet18")
        dataset_name = ckpt.get("dataset", dataset_name)
        n_cls_ckpt = int(ckpt.get("num_classes", num_classes))

        import torchvision.models as models

        if arch == "resnet18":
            teacher = models.resnet18(weights=None)
            teacher.conv1 = nn.Conv2d(
                3, 64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            teacher.maxpool = nn.Identity()
        elif arch == "resnet34":
            teacher = models.resnet34(weights=None)
            teacher.conv1 = nn.Conv2d(
                3, 64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            teacher.maxpool = nn.Identity()
        else:
            raise ValueError(f"Unsupported arch in teacher_ckpt: {arch}")

        teacher.fc = nn.Linear(teacher.fc.in_features, n_cls_ckpt)

        teacher.load_state_dict(ckpt["model_state"])

    else:
        try:
            teacher = load_model(
                model_name="resnet18",
                dataset=dataset_name,
                pretrained=True,
                classes=list(range(num_classes)),
            )
        except FileNotFoundError:
            # Fallback: use torchvision ImageNet-pretrained ResNet18
            from torchvision.models import resnet18, ResNet18_Weights
            teacher = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # For CIFAR we keep everything at 32x32 to match the continual learner.
    # Otherwise, fall back to the original 224px RDED recipe.
    if dataset_name.lower() in ("cifar100", "cifar-100", "cifar10", "cifar-10"):
        input_size = 32
        num_crop = 5
        factor = 2  # 2x2 mixing still yields 32x32 outputs
    else:
        input_size = 224
        num_crop = 5
        factor = 2
    n_candidates = per_class * (factor ** 2)

    cropper = MultiRandomCrop(num_crop=num_crop, size=input_size, factor=factor)

    def _get_norm(dataset: str):
        if dataset.lower() in ("cifar100", "cifar-100"):
            mean = (0.5071, 0.4867, 0.4408)
            std = (0.2675, 0.2565, 0.2761)
        elif dataset.lower() in ("cifar10", "cifar-10"):
            mean = (0.4914, 0.4822, 0.4465)
            std = (0.2470, 0.2435, 0.2616)
        else:
            mean = (0.485, 0.456, 0.406)
            std = (0.229, 0.224, 0.225)
        m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        s = torch.tensor(std, device=device).view(1, 3, 1, 1)
        return m, s

    mean_t, std_t = _get_norm(dataset_name)

    syn_x_list = []
    syn_y_list = []

    if debug:
        print(f"[RDED-API] distill start: classes={classes} per_class={per_class} input_size={input_size} num_crop={num_crop} factor={factor}")

    for c in classes:
        idx = (y == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue

        real_c = x[idx]

        # If this class has too few samples, repeat to ensure enough patches for target per_class
        need_imgs = max(1, (per_class * (factor ** 2) + num_crop - 1) // max(1, num_crop))
        if real_c.shape[0] < need_imgs:
            reps = (need_imgs + real_c.shape[0] - 1) // max(1, real_c.shape[0])
            real_c = real_c.repeat((reps, 1, 1, 1))[:need_imgs]

        real_c = F.interpolate(
            real_c, size=(input_size, input_size),
            mode="bilinear", align_corners=False
        )

        patches = []
        for img in real_c:
            pcs = cropper(img)
            patches.append(pcs)

        patches = torch.stack(patches, dim=0)
        Nc = patches.shape[0]

        labels_c = torch.full((Nc,), int(c), dtype=torch.long, device=device)

        patches = (patches - mean_t) / std_t

        selected = selector(
            n_candidates,
            teacher,
            patches,
            labels_c,
            input_size,
            m=num_crop,
        )

        avail = selected.shape[0]
        need_patches = per_class * (factor * factor)
        if avail < factor * factor:
            if debug:
                print(f"[RDED-API] class {c}: skipping (too few patches, avail={avail})")
            continue
        if avail < need_patches:
            # repeat selected to satisfy target per_class
            reps = (need_patches + avail - 1) // max(1, avail)
            selected = selected.repeat((reps, 1, 1, 1))[:need_patches]
            avail = selected.shape[0]
        eff_per_class = per_class
        selected = selected[: need_patches]

        if debug:
            print(f"[RDED-API] class {c}: real_imgs={real_c.shape[0]} patches={Nc} selected={avail} eff_pc={eff_per_class}")

        mixed = mix_images(selected, input_size, factor, eff_per_class)  # [eff_per_class, 3, input_size, input_size]

        # mix_images allocates on CPU by default; ensure we stay on the same device for normalization math.
        mixed = mixed.to(device)

        mixed = mixed * std_t + mean_t  # return to raw space so downstream transforms can normalize once

        syn_x_list.append(mixed.cpu())
        syn_y_list.append(torch.full((eff_per_class,), int(c), dtype=torch.long))

    if syn_x_list:
        x_s = torch.cat(syn_x_list, dim=0)
        y_s = torch.cat(syn_y_list, dim=0)
    else:
        x_s = x.detach().cpu().clone()
        y_s = y.detach().cpu().clone()

    if debug:
        uniq, counts = torch.unique(y_s, return_counts=True)
        print(f"[RDED-API] distill done: x_s={tuple(x_s.shape)} counts={[(int(u), int(c)) for u,c in zip(uniq, counts)]}")

    return x_s, y_s
