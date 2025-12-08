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
    torch.manual_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    x = x.to(device)
    y = y.to(device)

    classes = torch.unique(y).tolist()
    num_classes = max(int(c) for c in classes) + 1

    if teacher_ckpt is not None:
        ckpt = torch.load(teacher_ckpt, map_location=device)

        arch = ckpt.get("arch", "resnet18")
        dataset_name = ckpt.get("dataset", "cifar100")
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
        teacher = load_model(
            model_name="resnet18",
            dataset="cifar100",
            pretrained=True,
            classes=list(range(num_classes)),
        )

    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    input_size = 224 
    num_crop = 5       
    factor = 2  
    n_candidates = per_class * (factor ** 2)

    cropper = MultiRandomCrop(num_crop=num_crop, size=input_size, factor=factor)

    syn_x_list = []
    syn_y_list = []

    for c in classes:
        idx = (y == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue

        real_c = x[idx]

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

        selected = selector(
            n_candidates,
            teacher,
            patches,
            labels_c,
            input_size,
            m=num_crop,
        )

        mixed = mix_images(selected, input_size, factor, per_class)  # [per_class, 3, 224, 224]

        syn_x_list.append(mixed.cpu())
        syn_y_list.append(torch.full((per_class,), int(c), dtype=torch.long))

    if syn_x_list:
        x_s = torch.cat(syn_x_list, dim=0)
        y_s = torch.cat(syn_y_list, dim=0)
    else:
        x_s = x.detach().cpu().clone()
        y_s = y.detach().cpu().clone()

    return x_s, y_s
