# RDED/synthesize/api.py
from __future__ import annotations
from typing import Dict, Any, Tuple, Optional
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import ResNet
from torchvision import models

from .utils_lib import (
    MultiRandomCrop,
    normalize,
    denormalize,
    selector,
    mix_images,
    load_model,
    batched_forward,
    pad,
)

try:
    from RDED.synthesize.models import ConvNet
except Exception:
    try:
        from synthesize.models import ConvNet
    except Exception:
        ConvNet = None

def build_resnet18_cifar(num_classes: int) -> nn.Module:
    m = models.resnet18(weights=None)
    # CIFAR stem
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def build_resnet34_cifar(num_classes: int) -> nn.Module:
    m = models.resnet34(weights=None)
    # CIFAR stem
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m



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
    use_soft_labels: bool = False,
    kd_temp: float = 4.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    print(f"[api] use_soft_labels(arg)={use_soft_labels} kwargs_has_use_soft_labels={'use_soft_labels' in kwargs} kd_temp={kd_temp}")

    print("[api] ENTER distill_dataset grad_enabled:", torch.is_grad_enabled())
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
    use_full = bool(kwargs.get("full", True))
    print(f"[api] use_full={use_full} device={device} teacher_ckpt={teacher_ckpt} debug={debug}")

    import os
    if teacher_ckpt is not None:
        print("[api] teacher_ckpt(raw) =", teacher_ckpt)
        print("[api] teacher_ckpt(abs) =", os.path.abspath(teacher_ckpt))
        print("[api] teacher_ckpt(real) =", os.path.realpath(teacher_ckpt))
        print("[api] teacher_ckpt(exists) =", os.path.exists(teacher_ckpt))


    select_strategy = str(kwargs.get("select_strategy", "mixed")).lower()
    selector_bs = int(kwargs.get("selector_bs", 256))
    purity_filter = bool(kwargs.get("purity_filter", True))
    torch.manual_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    y_cpu = y.detach().cpu()
    classes = torch.unique(y_cpu).tolist()
    if not classes:
        return x.detach().cpu().clone(), y_cpu.clone()
    num_classes = max(int(c) for c in classes) + 1

    dataset_name = "cifar100"

    if teacher_ckpt is not None:
        ckpt = torch.load(teacher_ckpt, map_location=device)

        sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

        if "fc.weight" in sd:
            n_cls_ckpt = sd["fc.weight"].shape[0]
        elif "classifier.weight" in sd:
            n_cls_ckpt = sd["classifier.weight"].shape[0]
        else:
            n_cls_ckpt = int(ckpt.get("num_classes", num_classes))

        arch = ckpt.get("arch", "resnet18")
        dataset_name = ckpt.get("dataset", dataset_name)
        print(f"[api] Loaded teacher_ckpt arch={arch} dataset={dataset_name} num_classes={n_cls_ckpt} path={teacher_ckpt}")

        import torchvision.models as models
        

        if arch == "resnet18":
            teacher = build_resnet18_cifar(num_classes)
        elif arch == "resnet34":
            teacher = build_resnet34_cifar(num_classes)
        elif arch == "convnet":
            if ConvNet is None:
                raise ValueError("ConvNet not available; cannot load convnet teacher.")
            teacher = ConvNet(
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
            raise ValueError(f"Unsupported arch in teacher_ckpt: {arch}")

        teacher = teacher.to(device)
        missing, unexpected = teacher.load_state_dict(sd, strict=True)
        if debug:
            print(f"[api] teacher.load_state_dict strict=True missing={missing} unexpected={unexpected}")
        teacher.eval()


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
        num_crop = int(kwargs.get("num_crop", 5))
        factor = int(kwargs.get("factor", 2))
    else:
        input_size = 224
        num_crop = int(kwargs.get("num_crop", 5))
        factor = int(kwargs.get("factor", 2))
    n_candidates = per_class * (factor ** 2)
    num_crop_eff = num_crop if factor > 1 else 1  # avoid aggressive random resized crops when factor==1

    use_soft_labels = bool(use_soft_labels or kwargs.get("soft_labels", False))
    kd_temp = float(kd_temp)

    

    def _label_reconstruct_regions(x_syn: torch.Tensor, y_syn: torch.Tensor):
        """
        Correct RDED-style region relabeling:
        - Regions are the fixed grid tiles used by mix_images (N = factor^2),
        NOT random crops (K = num_crop).
        Returns:
        x_out: [B*N,3,ps,ps] if factor>1 else [B,3,H,W]
        y_out: [B*N,K] soft labels (or [B,K] if factor==1)
        """
        if (not use_soft_labels) or x_syn.numel() == 0:
            return x_syn, y_syn

        xs = x_syn.detach().to(device)
        if xs.dtype == torch.uint8:
            xs = xs.float().div(255.0)
        xs = xs.clamp(0.0, 1.0)

        B, C, H, W = xs.shape
        f = int(factor)

        if f == 1:
            # N=1 => the only "region" is the whole distilled image (paper low-res setting)
            x_regions = xs
            x_norm = normalize(x_regions)
            with torch.no_grad():
                logits = batched_forward(teacher, x_norm, batch_size=selector_bs, device=device)
                probs = torch.softmax(logits / kd_temp, dim=1).detach().cpu()
            return x_regions.detach().cpu(), probs

        # factor>1: split into fixed grid tiles (regions)
        ps = H // f
        assert H % f == 0 and W % f == 0, "input_size must be divisible by factor"

        # [B, C, f, ps, f, ps] -> [B, f, f, C, ps, ps] -> [B*f*f, C, ps, ps]
        tiles = xs.view(B, C, f, ps, f, ps).permute(0, 2, 4, 1, 3, 5).contiguous()
        x_regions = tiles.view(B * f * f, C, ps, ps)

        x_norm = normalize(x_regions)
        with torch.no_grad():
            logits = batched_forward(teacher, x_norm, batch_size=selector_bs, device=device)
            probs = torch.softmax(logits / kd_temp, dim=1).detach().cpu()

        return x_regions.detach().cpu(), probs

        
    @torch.no_grad()
    def reconstruct_labels_multicrop(x_s_cpu: torch.Tensor) -> torch.Tensor:
        xs = x_s_cpu.to(device)
        if xs.dtype == torch.uint8:
            xs = xs.float().div(255.0)
        xs = xs.clamp(0.0, 1.0)

        # IMPORTANT: if factor==1, do NOT random-crop for label reconstruction.
        # Use the full image so labels match how you train/eval.
        if factor <= 1:
            x_in = normalize(xs)
            logits = batched_forward(teacher, x_in, batch_size=selector_bs, device=device)
            probs = torch.softmax(logits / kd_temp, dim=1)
            return probs.detach().cpu().float()

        # otherwise, do the normal multicrop path
        cropper = MultiRandomCrop(num_crop=num_crop, size=input_size, factor=factor)
        crops = []
        for img in xs:
            crops.append(cropper(img))          # [m,3,H,W]
        crops = torch.cat(crops, dim=0)         # [B*m,3,H,W]
        crops = normalize(crops)

        logits = batched_forward(teacher, crops, batch_size=selector_bs, device=device)
        probs = torch.softmax(logits / kd_temp, dim=1)  # [B*m,K]
        B = xs.shape[0]
        probs = probs.view(B, num_crop, -1).mean(dim=1) # [B,K]
        return probs.detach().cpu().float()

    def _distill_full(x_raw: torch.Tensor, y_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if device.type != "cuda":
            raise RuntimeError("Full RDED distillation requires CUDA.")
        if device.index is not None:
            torch.cuda.set_device(device.index)

        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image
        from torchvision import transforms
        try:
            from RDED.validation.utils import ImageFolder as RDEDImageFolder
        except Exception:
            from validation.utils import ImageFolder as RDEDImageFolder
        from .main import init_images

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

        from copy import deepcopy

        cls_list = sorted(int(c) for c in classes)
        counts = {c: int((y_raw == c).sum().item()) for c in cls_list}
        if not counts:
            return x_raw.clone(), y_raw.clone()
        required = per_class * (factor ** 2)
        mipc = int(kwargs.get("mipc", 0)) or max(required, min(counts.values()))
        mipc = max(mipc, required)

        teacher_use = deepcopy(teacher)

        def _prune_head(model: nn.Module, class_ids: list[int]) -> None:
            if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
                old = model.fc
                idx = torch.tensor(class_ids, dtype=torch.long, device=old.weight.device)
                new = nn.Linear(old.in_features, len(class_ids), bias=old.bias is not None).to(old.weight.device)
                new.weight.data.copy_(old.weight.data.index_select(0, idx))
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data.index_select(0, idx))
                model.fc = new
                return
            if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
                old = model.classifier
                idx = torch.tensor(class_ids, dtype=torch.long, device=old.weight.device)
                new = nn.Linear(old.in_features, len(class_ids), bias=old.bias is not None).to(old.weight.device)
                new.weight.data.copy_(old.weight.data.index_select(0, idx))
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data.index_select(0, idx))
                model.classifier = new
                return
            raise ValueError("Unsupported teacher head for class pruning.")

        _prune_head(teacher_use, cls_list)
        teacher_use.eval()
        for p in teacher_use.parameters():
            p.requires_grad = False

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
                idx = (y_raw == c).nonzero(as_tuple=True)[0].cpu()
                if idx.numel() == 0:
                    continue
                if idx.numel() < mipc:
                    reps = (mipc + idx.numel() - 1) // idx.numel()
                    idx = idx.repeat(reps)
                perm = torch.randperm(idx.numel(), generator=g)[:mipc]
                idx = idx[perm]
                for j, id_val in enumerate(idx.tolist()):
                    img = _to_uint8(x_raw[id_val])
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
            with torch.no_grad():
                init_images(args, model=teacher_use)

            syn_ds = RDEDImageFolder(
                classes=list(range(len(cls_list))),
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
                return x_raw.clone(), y_raw.clone()
            x_s = torch.stack(xs, dim=0)
            y_s = torch.tensor(ys, dtype=torch.long)
            print("[api][return] x_s:", tuple(x_s.shape), x_s.dtype, float(x_s.min()), float(x_s.max()))
            if isinstance(y_s, torch.Tensor):
                print("[api][return] y_s:", tuple(y_s.shape), y_s.dtype,
                    ("min/max", int(y_s.min()), int(y_s.max())) if y_s.dtype in (torch.int64, torch.int32, torch.int16) else
                    ("row_sum_mean", float(y_s.sum(dim=-1).mean()) if y_s.dim() > 1 else None))
            else:
                print("[api][return] y_s is not tensor:", type(y_s))

            return x_s, y_s

    if use_full:

        print("[api] TRY _distill_full() ...")
        try:
            x_s, y_s = _distill_full(x.detach().cpu(), y_cpu)
            if debug and teacher is not None and isinstance(y_s, torch.Tensor) and y_s.dim() == 1:
                with torch.no_grad():
                    # x_s is raw in [0,1]; teacher expects normalized
                    xs_dev = x_s.to(device)
                    if xs_dev.dtype == torch.uint8:
                        xs_dev = xs_dev.float().div(255.0)
                    xs_dev = xs_dev.clamp(0.0, 1.0)

                    xs_norm = normalize(xs_dev)
                    logits = batched_forward(teacher, xs_norm, batch_size=selector_bs, device=device)
                    pred = logits.argmax(dim=1).detach().cpu()
                    acc = (pred == y_s).float().mean().item() * 100.0
                    print(f"[DIAG] teacher acc on distilled vs HARD y_s (pre-soft): {acc:.2f}%")
            if use_soft_labels:
                x_s, y_s = _label_reconstruct_regions(x_s, y_s)
                print("[api][return] y_s: SOFT", y_s.shape, y_s.dtype,
                    "row_sum[:3]=", y_s[:3].sum(1).tolist())

            if kwargs.get("debug", False):
                print("[api][return] x_s:", tuple(x_s.shape), x_s.dtype, float(x_s.min()), float(x_s.max()))
                if isinstance(y_s, torch.Tensor) and y_s.dim() == 2:
                    print("[api][return] y_s: SOFT shape=", tuple(y_s.shape), "dtype=", y_s.dtype,
                          "row_sum_first3=", y_s[:3].sum(dim=1).tolist())
                else:
                    print("[api][return] y_s: HARD shape=", tuple(y_s.shape), "dtype=", getattr(y_s, "dtype", None),
                          "min/max", (int(y_s.min()), int(y_s.max())) if isinstance(y_s, torch.Tensor) and y_s.numel() > 0 else None)

            if debug:
                if isinstance(y_s, torch.Tensor) and y_s.dim() == 1 and y_s.dtype in (torch.int64, torch.int32, torch.int16):
                    uniq, counts = torch.unique(y_s, return_counts=True)
                    print(f"[RDED-API] distill done (full): x_s={tuple(x_s.shape)} counts={[(int(u), int(c)) for u,c in zip(uniq, counts)]}")
                else:
                    print(f"[RDED-API] distill done (full): x_s={tuple(x_s.shape)} soft_labels={getattr(y_s, 'shape', None)}")
            return x_s, y_s
        except Exception as e:
            print(f"[RDED-API] full distill failed, falling back to in-memory: {e}")
            raise

    # ---------------------------
    # Official-equivalent in-memory RDED synthesis fallback
    # ---------------------------
    x = x.detach().to(device)

    if x.dtype == torch.uint8:
        x = x.float().div(255.)
    elif x.max() > 1.5:   # heuristic
        x = x.float().div(255.)
    x = x.clamp(0, 1)

    y = y.detach().to(device)


    # IMPORTANT: match official synthesize/main.py normalize (ImageNet stats),
    # NOT CIFAR stats. You already import `normalize`/`denormalize` from utils_lib.
    # This assumes x is in [0,1]. If your x is 0..255 uint8, convert first.

    input_size = 32 if dataset_name.lower() in ("cifar100", "cifar-100", "cifar10", "cifar-10") else 224
    num_crop = int(kwargs.get("num_crop", 5))
    factor = int(kwargs.get("factor", 2))
    mipc = int(kwargs.get("mipc", 0))  # optional: size of per-class candidate pool
    if mipc <= 0:
        # at least enough images to supply patches, but better to set mipc explicitly (e.g., 300)
        mipc = max(300, per_class * (factor ** 2))

    cropper = MultiRandomCrop(num_crop=num_crop, size=input_size, factor=factor)

    syn_x_list: list[torch.Tensor] = []
    syn_y_list: list[torch.Tensor] = []

    # deterministic sampling
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    for c in classes:
        c_int = int(c)
        idx_c = (y == c_int).nonzero(as_tuple=True)[0]
        if idx_c.numel() == 0:
            continue

        # sample mipc real images for this class
        idx_c_cpu = idx_c.detach().cpu()
        if idx_c_cpu.numel() >= mipc:
            perm = torch.randperm(idx_c_cpu.numel(), generator=g)[:mipc]
            idx_take = idx_c_cpu[perm]
        else:
            # repeat if too few
            reps = (mipc + idx_c_cpu.numel() - 1) // max(1, idx_c_cpu.numel())
            idx_rep = idx_c_cpu.repeat(reps)[:mipc]
            perm = torch.randperm(idx_rep.numel(), generator=g)
            idx_take = idx_rep[perm]

        real_c = x[idx_take.to(device)]  # [mipc,3,H,W]

        # Ensure spatial size is input_size (official uses padding inside selector; ok if smaller)
        if real_c.shape[-1] != input_size or real_c.shape[-2] != input_size:
            real_c = F.interpolate(real_c, size=(input_size, input_size), mode="bilinear", align_corners=False)

        # Build patches tensor like official init_images():
        # images: [mipc, num_crop, 3, s, s] where s = input_size//factor (from MultiRandomCrop)
        patch_list = []
        for img in real_c:
            pcs = cropper(img)  # [num_crop,3,s,s]
            pcs = normalize(pcs)  # apply ImageNet normalize (broadcast over batch dim)
            patch_list.append(pcs)
        images = torch.stack(patch_list, dim=0)  # [mipc, num_crop, 3, s, s]

        labels = torch.full((images.shape[0],), c_int, dtype=torch.long, device=device)

        # Official selector chooses best crop per image, then ranks, then takes top n = ipc*factor^2 patches
        n_patches = per_class * (factor ** 2)
        selected_patches = selector(
            n_patches, teacher, images, labels, input_size,
            m=num_crop, device=device, batch_size=selector_bs
        )


        # Stitch into per_class images
        mixed = mix_images(selected_patches, input_size, factor, per_class)  # [per_class,3,input_size,input_size]

        # Official saves denormalized pixels; return pixel-space tensors too
        mixed = denormalize(mixed).clamp(0.0, 1.0)

        syn_x_list.append(mixed.detach().cpu())
        syn_y_list.append(torch.full((per_class,), c_int, dtype=torch.long))

    if syn_x_list:
        x_s = torch.cat(syn_x_list, dim=0)
        y_s = torch.cat(syn_y_list, dim=0)
    else:
        x_s = x.detach().cpu().clone()
        y_s = y.detach().cpu().clone()

    if use_soft_labels:
        x_s, y_s = _label_reconstruct_regions(x_s, y_s)

    print("[api][return] x_s:", tuple(x_s.shape), x_s.dtype, float(x_s.min()), float(x_s.max()))
    if isinstance(y_s, torch.Tensor):
        if y_s.dim() == 2:
            print("[api][return] y_s: SOFT shape=", tuple(y_s.shape), "dtype=", y_s.dtype,
                  "row_sum_first3=", y_s[:3].sum(dim=1).tolist())
        else:
            print("[api][return] y_s: HARD shape=", tuple(y_s.shape), "dtype=", y_s.dtype,
                  "min/max", (int(y_s.min()), int(y_s.max())) if y_s.numel() > 0 else None)
    else:
        print("[api][return] y_s is not tensor:", type(y_s))


    return x_s, y_s
