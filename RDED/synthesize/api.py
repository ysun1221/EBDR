from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .utils import load_model

from tqdm import tqdm
from torchvision import transforms
from .utils import MultiRandomCrop, normalize, denormalize, selector, mix_images, pad
from validation.utils import ImageFolder
import numpy as np
from PIL import Image
import os

def save_images(args, images, class_id):
    for id in range(images.shape[0]):
        dir_path = "{}/{:05d}".format(args.syn_data_path, class_id)
        place_to_store = dir_path + "/class{:05d}_id{:05d}.jpg".format(class_id, id)
        os.makedirs(dir_path, exist_ok=True)
        image_np = images[id].data.cpu().numpy().transpose((1, 2, 0))
        pil_image = Image.fromarray((image_np * 255).astype(np.uint8))
        pil_image.save(place_to_store)

def init_images_cuda(args, model, device: torch.device):
    trainset = ImageFolder(
        classes=args.classes,
        ipc=args.mipc,
        shuffle=True,
        root=args.train_dir,
        transform=None,
    )
    trainset.transform = transforms.Compose([
        transforms.ToTensor(),
        MultiRandomCrop(num_crop=args.num_crop, size=args.input_size, factor=args.factor),
        normalize,
    ])

    train_loader = torch.utils.data.DataLoader(
        trainset,
        batch_size=args.mipc,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    for c, (images, labels) in enumerate(tqdm(train_loader)):

        if c == 0:
            # images might be 4D or 5D depending on MultiRandomCrop implementation
            print("[DBG DISTILL LOADER] images.shape=", tuple(images.shape),
                "labels min/max=", int(labels.min()), int(labels.max()),
                "labels uniq head=", labels.unique()[:10].tolist())
            # print rough stats on the tensor that is about to go into selector (may be already normalized)
            t = images if images.dim() == 4 else images.reshape(-1, *images.shape[-3:])
            print("[DBG DISTILL LOADER] stats min/max/mean/std=",
                float(t.min()), float(t.max()), float(t.mean()), float(t.std(unbiased=False)))

            # PROBE: make the probe match selector() behavior (pad crop -> args.input_size)
            probe = t[:8].to(device, non_blocking=True)   # device is cuda in your run
            probe = pad(probe, args.input_size)           # e.g., 112 -> 224 for vit + factor=2
            with torch.no_grad():
                out = model(probe)
            print("[DBG TEACHER OUT] logits.shape=", tuple(out.shape),
                "probe.shape=", tuple(probe.shape))



        images = selector(
            args.ipc * args.factor**2,
            model,
            images,
            labels,
            args.input_size,
            m=args.num_crop,
            device=device,
        )
        images = mix_images(images, args.input_size, args.factor, args.ipc)
        save_images(args, denormalize(images), c)

class SubsetLogits(nn.Module):
    def __init__(self, teacher, keep_idx):
        super().__init__()
        self.teacher = teacher
        self.register_buffer("keep_idx", torch.tensor(keep_idx, dtype=torch.long))

    def forward(self, x):
        logits = self.teacher(x)
        return logits.index_select(1, self.keep_idx.to(logits.device))


class CpuLogitsWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out.detach().cpu()


def distill_dataset(
    x: torch.Tensor,
    y: torch.Tensor,
    per_class: int,
    iters: int = 500,
    lr: float = 0.1,
    augment: bool = True,
    seed: int = 1,
    device: str = "cuda",
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RDED synthesis only (official pipeline) using temporary ImageFolder input.
    Returns distilled images and labels as tensors.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[RDED-API] distill_dataset entry device={device} per_class={per_class}")
    if device.type != "cuda":
        raise RuntimeError("RDED synthesis requires CUDA.")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    y_cpu = y.detach().cpu()
    classes = torch.unique(y_cpu).tolist()
    print(f"[RDED-API] classes_in_batch={sorted(int(c) for c in classes)}")
    if not classes:
        return x.detach().cpu().clone(), y_cpu.clone()

    dataset_name = str(
        kwargs.get("dataset_name")
        or kwargs.get("dataset")
        or kwargs.get("subset")
        or "cifar100"
    )
    dataset_lower = dataset_name.lower()
    dataset_key = dataset_lower
    if dataset_lower == "cifar-10":
        dataset_key = "cifar10"
    elif dataset_lower == "cifar-100":
        dataset_key = "cifar100"
    elif dataset_lower == "imagenet1k":
        dataset_key = "imagenet-1k"

    default_input = 224
    if dataset_key in ("cifar100", "cifar10"):
        default_input = 32
    elif dataset_key == "tinyimagenet":
        default_input = 64
    input_size = int(kwargs.get("input_size", default_input))
    num_crop = int(kwargs.get("num_crop", 1))
    factor = int(kwargs.get("factor", 2))
    mipc = int(kwargs.get("mipc", 600))
    mipc = max(mipc, per_class * (factor ** 2))

    dataset_nclass = {
        "cifar10": 10,
        "cifar100": 100,
        "tinyimagenet": 200,
        "imagenet-10": 10,
        "imagenet-nette": 10,
        "imagenet-woof": 10,
        "imagenet-100": 100,
        "imagenet-1k": 1000,
        "imagenet1k": 1000,
    }
    full_nclass = int(kwargs.get("nclass") or dataset_nclass.get(dataset_key, 0))
    if full_nclass <= 0:
        full_nclass = max(int(c) for c in classes) + 1
    full_classes = list(range(full_nclass))
    model_name = str(
        kwargs.get("arch_name")
        or kwargs.get("teacher_arch")
        or kwargs.get("model_name")
        or "resnet18"
    )

    print(
        "[RDED-API] teacher config:",
        f"dataset={dataset_key}",
        f"model={model_name}",
        f"full_nclass={full_nclass}",
        f"input_size={input_size}",
        f"num_crop={num_crop}",
        f"factor={factor}",
        f"mipc={mipc}",
    )
    teacher = load_model(
        model_name=model_name,
        dataset=dataset_key,
        pretrained=True,
        classes=full_classes,
    )
    teacher = teacher.cuda()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    cls_list = sorted(int(c) for c in classes)
    teacher_use = SubsetLogits(teacher, cls_list)

    

    from .main import init_images
    try:
        from RDED.validation.utils import ImageFolder as RDEDImageFolder
    except Exception:
        from validation.utils import ImageFolder as RDEDImageFolder

    def _to_uint8(img: torch.Tensor) -> torch.Tensor:
        if img.dim() != 3:
            raise ValueError("Expected image tensor [C,H,W].")
        img = img.detach().cpu()
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        if img.dtype != torch.uint8:
            img = img.float()
            if img.max().item() <= 1.0 and img.min().item() >= 0.0:
                img = img * 255.0
            img = img.clamp(0, 255).round().to(torch.uint8)
        return img.permute(1, 2, 0)

    with TemporaryDirectory() as td:
        td = Path(td)
        train_dir = td / "train"
        syn_dir = td / "syn"
        train_dir.mkdir()
        syn_dir.mkdir()

        g = torch.Generator().manual_seed(seed)
        for c in cls_list:
            class_dir = train_dir / f"{c:05d}"
            class_dir.mkdir()
            idx = (y_cpu == c).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            if idx.numel() < mipc:
                reps = (mipc + idx.numel() - 1) // idx.numel()
                idx = idx.repeat(reps)
            perm = torch.randperm(idx.numel(), generator=g)[:mipc]
            idx = idx[perm]
            for j, id_val in enumerate(idx.tolist()):
                img = _to_uint8(x[id_val])
                Image.fromarray(img.numpy()).save(class_dir / f"img_{j:05d}.png")

        args = Namespace(
            classes=cls_list,
            nclass=len(cls_list),
            mipc=mipc,
            ipc=per_class,
            num_crop=num_crop,
            input_size=input_size,
            factor=factor,
            syn_data_path=str(syn_dir),
            train_dir=str(train_dir),
            workers=0,
        )
        teacher_use_cpu = CpuLogitsWrapper(teacher_use)
        with torch.no_grad():
            dummy = torch.zeros(2, 3, input_size, input_size, device=device)
            out = teacher_use(dummy)
            print("[DBG TEACHER_USE FINAL] out.shape=", tuple(out.shape), "expected=", len(cls_list))
            assert out.shape[1] == len(cls_list), "teacher_use is not subsetted!"
            init_images_cuda(args, model=teacher_use, device=torch.device("cuda"))

        syn_classes = list(range(len(cls_list)))
        syn_ds = RDEDImageFolder(
            classes=syn_classes,
            ipc=per_class,
            mem=True,
            shuffle=False,
            root=str(syn_dir),
            transform=transforms.ToTensor(),
        )

        xs, ys = [], []
        for i in range(len(syn_ds)):
            xi, yi = syn_ds[i]
            xs.append(xi)
            ys.append(cls_list[int(yi)])
        if not xs:
            return x.detach().cpu().clone(), y_cpu.clone()

        x_s = torch.stack(xs, dim=0)
        y_s = torch.tensor(ys, dtype=torch.long)
        return x_s, y_s