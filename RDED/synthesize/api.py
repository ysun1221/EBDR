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
import torch.nn.functional as F

from tqdm import tqdm
from torchvision import transforms
from .utils import MultiRandomCrop, normalize, denormalize, selector, mix_images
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
        num_select = args.ipc * args.factor**2

        if bool(getattr(args, "interaction_energy", False)) and float(getattr(args, "interaction_lambda", 0.0)) > 0:
            images = selector_with_interaction(
                num_select,
                model,
                images,
                labels,
                args.input_size,
                m=args.num_crop,
                device=device,
                factor=args.factor,
                interaction_lambda=float(getattr(args, "interaction_lambda", 0.005)),
                pool_mult=float(getattr(args, "interaction_pool_mult", 2.0)),
                temp=float(getattr(args, "interaction_temp", 2.0)),
                steps=int(getattr(args, "interaction_steps", 5)),
            )
        else:
            images = selector(
                num_select,
                model,
                images,
                labels,
                args.input_size,
                m=args.num_crop,
                device=device,
            )
        images = mix_images(images, args.input_size, args.factor, args.ipc)
        save_images(args, denormalize(images), c)


class CpuLogitsWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out.detach().cpu()


class SliceLogitsWrapper(nn.Module):
    """Return logits only for the classes currently being distilled.

    RDED ImageFolder labels are local to args.classes, so a current CL model
    with full 100-way/200-way outputs must be sliced to the current class list
    before selector() computes CE scores.
    """

    def __init__(self, model: nn.Module, classes):
        super().__init__()
        self.model = model
        self.register_buffer("classes", torch.tensor([int(c) for c in classes], dtype=torch.long))

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 2 and self.classes.numel() > 0:
            idx = self.classes.to(device=out.device)
            if int(idx.max().item()) < out.size(1):
                out = out.index_select(1, idx)
        return out


def _flatten_feature_tensor(feats: torch.Tensor) -> torch.Tensor:
    if isinstance(feats, (tuple, list)):
        feats = feats[0]

    if feats.dim() == 4:
        feats = F.adaptive_avg_pool2d(feats, 1).flatten(1)
    elif feats.dim() == 3:
        # ViT-like output: use CLS token if present.
        feats = feats[:, 0]
    elif feats.dim() > 2:
        feats = feats.flatten(1)

    return feats


@torch.no_grad()
def _interaction_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Feature extractor for interaction energy.
    Falls back to logits if the model does not expose features.
    """
    base = model.module if hasattr(model, "module") else model

    if hasattr(model, "features"):
        feats = model.features(x)
    elif hasattr(base, "features"):
        feats = base.features(x)
    elif hasattr(model, "forward_features"):
        feats = model.forward_features(x)
    elif hasattr(base, "forward_features"):
        feats = base.forward_features(x)
    elif hasattr(base, "model") and hasattr(base.model, "features"):
        feats = base.model.features(x)
    elif hasattr(base, "model") and hasattr(base.model, "forward_features"):
        feats = base.model.forward_features(x)
    else:
        feats = model(x)

    feats = _flatten_feature_tensor(feats)
    return F.normalize(feats.float(), dim=1)


@torch.no_grad()
def selector_with_interaction(
    num_select: int,
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    input_size: int,
    m: int,
    device: torch.device,
    factor: int,
    interaction_lambda: float = 0.05,
    pool_mult: float = 2.0,
    temp: float = 2.0,
    steps: int = 5,
):
    """
    Paper-style mean-field EBDR selector.

    This follows Algorithm 1 more closely:
      1. Treat all generated crops as patch pool Gamma.
      2. Compute unary CE energy E(gamma; y).
      3. Compute normalized feature u(gamma).
      4. Build a top-L candidate pool, L = pool_mult * W.
      5. For each composite, run mean-field slot updates.
      6. Decode selected patches without replacement.
    """
    num_select = int(num_select)
    factor = max(1, int(factor))
    slots_per_composite = factor ** 2
    num_composites = max(1, num_select // slots_per_composite)

    lam = float(interaction_lambda)
    tau = max(float(temp), 1e-6)
    steps = max(1, int(steps))

    # Fallback: if no pairwise term, use original unary selector.
    if lam <= 0:
        return selector(
            num_select,
            model,
            images,
            labels,
            input_size,
            m=m,
            device=device,
        )

    # MultiRandomCrop usually returns [B, K, C, H, W].
    # Some versions may already return [B*K, C, H, W].
    if images.dim() == 5:
        b, k, c, h, w = images.shape
        patch_pool = images.reshape(b * k, c, h, w)
    elif images.dim() == 4:
        patch_pool = images
    else:
        raise ValueError(f"Unexpected crop tensor shape: {tuple(images.shape)}")

    patch_pool = patch_pool.to(device, non_blocking=True)

    if patch_pool.size(0) == 0:
        return patch_pool.detach().cpu()

    # In init_images_cuda, each batch corresponds to one class.
    target_label = int(labels.view(-1)[0].item())

    # Safety: if teacher logits are sliced to local class list, labels should be local.
    # If not, fall back to 0 to avoid crash, matching the previous code behavior.
    logits_chunks = []
    feat_chunks = []
    bs = 256

    model.eval()

    for st in range(0, patch_pool.size(0), bs):
        xb = patch_pool[st:st + bs]

        xb_model = xb
        if xb_model.dim() == 4 and (
            xb_model.shape[-2] != int(input_size) or xb_model.shape[-1] != int(input_size)
        ):
            xb_model = F.interpolate(
                xb_model,
                size=(int(input_size), int(input_size)),
                mode="bilinear",
                align_corners=False,
            )

        out = model(xb_model)
        if isinstance(out, (tuple, list)):
            out = out[0]

        if target_label < 0 or target_label >= out.size(1):
            safe_label = 0
        else:
            safe_label = target_label

        logits_chunks.append(out.detach())

        feats = _interaction_features(model, xb_model)
        feat_chunks.append(feats.detach())

    logits_all = torch.cat(logits_chunks, dim=0)
    feats_all = torch.cat(feat_chunks, dim=0)

    safe_label = target_label
    if safe_label < 0 or safe_label >= logits_all.size(1):
        safe_label = 0

    targets = torch.full(
        (logits_all.size(0),),
        safe_label,
        dtype=torch.long,
        device=device,
    )

    unary_all = F.cross_entropy(logits_all, targets, reduction="none")
    unary_all = unary_all - unary_all.min()

    # Paper uses top-L = 2W. Here W = num_select.
    top_l = max(num_select, int(round(float(pool_mult) * num_select)))
    top_l = min(top_l, patch_pool.size(0))

    top_idx = torch.argsort(unary_all, descending=False)[:top_l]

    cand_imgs = patch_pool.index_select(0, top_idx)
    cand_unary = unary_all.index_select(0, top_idx)
    cand_feats = feats_all.index_select(0, top_idx)
    cand_feats = F.normalize(cand_feats.float(), dim=1)

    selected_global = []
    available = torch.ones(top_l, dtype=torch.bool, device=device)

    for _ in range(num_composites):
        cand_ids = torch.nonzero(available, as_tuple=False).view(-1)

        if cand_ids.numel() < slots_per_composite:
            # If not enough unused candidates remain, allow reuse from full top-L pool.
            cand_ids = torch.arange(top_l, device=device)

        L = cand_ids.numel()
        S = min(slots_per_composite, num_select - len(selected_global), L)

        if S <= 0:
            break

        unary = cand_unary.index_select(0, cand_ids)
        feats = cand_feats.index_select(0, cand_ids)

        # q_s(gamma) initialized from unary energy.
        q = torch.softmax(-unary.unsqueeze(0).repeat(S, 1) / tau, dim=1)

        for _step in range(steps):
            # ubar_s = sum_gamma q_s(gamma) u(gamma)
            ubar = q @ feats

            q_new = []
            for s in range(S):
                interaction = torch.zeros(L, device=device)

                for sp in range(S):
                    if sp == s:
                        continue

                    # I = lambda * (1 - u(gamma)^T ubar_sp)
                    sim = feats @ ubar[sp]
                    interaction = interaction + lam * (1.0 - sim)

                energy = unary + interaction
                q_s = torch.softmax(-energy / tau, dim=0)
                q_new.append(q_s)

            q = torch.stack(q_new, dim=0)

        # Decode without replacement inside this composite.
        used_local = torch.zeros(L, dtype=torch.bool, device=device)
        chosen_local = []

        slot_conf = q.max(dim=1).values
        slot_order = torch.argsort(slot_conf, descending=True)

        for s in slot_order.tolist():
            probs = q[s].clone()
            probs[used_local] = -float("inf")

            best = int(torch.argmax(probs).item())
            used_local[best] = True
            chosen_local.append(best)

            if len(chosen_local) >= S:
                break

        chosen_ids = cand_ids[torch.tensor(chosen_local, dtype=torch.long, device=device)]

        for idx in chosen_ids.tolist():
            selected_global.append(idx)
            available[idx] = False

        if len(selected_global) >= num_select:
            break

    if len(selected_global) == 0:
        return cand_imgs[:num_select].detach().cpu()

    selected_global = selected_global[:num_select]
    selected_tensor = torch.tensor(selected_global, dtype=torch.long, device=device)

    selected_imgs = cand_imgs.index_select(0, selected_tensor)

    print(
        "[RDED-API] full mean-field EBDR:",
        f"lambda={lam}",
        f"tau={tau}",
        f"steps={steps}",
        f"top_l={top_l}",
        f"num_select={num_select}",
        f"slots_per_composite={slots_per_composite}",
        flush=True,
    )

    return selected_imgs.detach().cpu()


def select_raw_images_by_rded_score(
    x: torch.Tensor,
    y_cpu: torch.Tensor,
    cls_list,
    model: nn.Module,
    input_size: int,
    num_crop: int,
    factor: int,
    mipc: int,
    per_class: int,
    seed: int,
    device: torch.device,
):
    """
    RDED-selected raw replay.

    We use RDED-style MultiRandomCrop scoring to rank source images, but return
    the original raw images instead of the selected crop/mixed image.

    For each source image:
      1. Generate num_crop RDED crops.
      2. Score each crop with CE under the RDED/current teacher.
      3. Use the best crop score as the image score.
      4. Select top per_class source images.
    """
    model.eval()

    x_cpu = x.detach().cpu()
    y_cpu = y_cpu.detach().cpu().long()

    crop_transform = transforms.Compose([
        MultiRandomCrop(num_crop=num_crop, size=input_size, factor=factor),
        normalize,
    ])

    g = torch.Generator().manual_seed(int(seed))

    selected_x = []
    selected_y = []

    cls_to_local = {int(c): i for i, c in enumerate(cls_list)}

    for c in cls_list:
        c = int(c)
        local_label = int(cls_to_local[c])

        idx = (y_cpu == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue

        if idx.numel() < mipc:
            reps = (mipc + idx.numel() - 1) // idx.numel()
            idx = idx.repeat(reps)

        perm = torch.randperm(idx.numel(), generator=g)[:mipc]
        cand_idx = idx[perm]

        scores = []
        bs = 128

        with torch.no_grad():
            for st in range(0, cand_idx.numel(), bs):
                ed = min(st + bs, cand_idx.numel())
                ids = cand_idx[st:ed]

                crop_batches = []
                for id_val in ids.tolist():
                    img = x_cpu[id_val]

                    if not img.dtype.is_floating_point:
                        img = img.float()
                        if float(img.max()) > 1.5:
                            img = img / 255.0

                    crops = crop_transform(img)

                    if crops.dim() == 3:
                        crops = crops.unsqueeze(0)

                    crop_batches.append(crops)

                crops = torch.stack(crop_batches, dim=0)
                b, k = crops.size(0), crops.size(1)

                crops = crops.view(b * k, *crops.shape[2:]).to(device, non_blocking=True)

                logits = model(crops)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]

                targets = torch.full(
                    (b * k,),
                    local_label,
                    dtype=torch.long,
                    device=device,
                )

                ce = F.cross_entropy(logits, targets, reduction="none").view(b, k)

                # RDED score = lower CE / higher confidence.
                best_score = -ce.min(dim=1).values
                scores.append(best_score.detach().cpu())

        if not scores:
            continue

        scores = torch.cat(scores, dim=0)
        order = torch.argsort(scores, descending=True)
        take = order[:int(per_class)]

        chosen = cand_idx[take]

        selected_x.append(x_cpu[chosen])
        selected_y.append(torch.full((chosen.numel(),), c, dtype=torch.long))

    if not selected_x:
        return x_cpu[:0], y_cpu[:0]

    return torch.cat(selected_x, dim=0), torch.cat(selected_y, dim=0)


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

    cls_list = sorted(int(c) for c in classes)
    teacher_model = kwargs.get("teacher_model", None)

    print(
        "[RDED-API] teacher config:",
        f"dataset={dataset_key}",
        f"model={model_name}",
        f"full_nclass={full_nclass}",
        f"input_size={input_size}",
        f"num_crop={num_crop}",
        f"factor={factor}",
        f"mipc={mipc}",
        f"teacher_source={'current_model' if teacher_model is not None else 'pretrained'}",
    )

    if teacher_model is not None:
        # Use the frozen current CL model passed by Mammoth for patch scoring.
        # It already handles normalization; here we only slice full logits to
        # the current class list so selector() receives local-class logits.
        teacher = SliceLogitsWrapper(teacher_model, cls_list).to(device)
        teacher.eval()
    else:
        teacher = load_model(
            model_name=model_name,
            dataset=dataset_key,
            pretrained=True,
            classes=full_classes,
        )
        teacher = nn.DataParallel(teacher).cuda()
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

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

    teacher_use = teacher
    if teacher_model is None and cls_list:
        try:
            model_obj = teacher_use.module if hasattr(teacher_use, "module") else teacher_use
            if hasattr(model_obj, "fc") and isinstance(model_obj.fc, nn.Linear):
                old = model_obj.fc
                idx = torch.tensor(cls_list, dtype=torch.long, device=old.weight.device)
                new = nn.Linear(old.in_features, len(cls_list), bias=old.bias is not None).to(old.weight.device)
                new.weight.data.copy_(old.weight.data.index_select(0, idx))
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data.index_select(0, idx))
                model_obj.fc = new
            elif hasattr(model_obj, "classifier") and isinstance(model_obj.classifier, nn.Linear):
                old = model_obj.classifier
                idx = torch.tensor(cls_list, dtype=torch.long, device=old.weight.device)
                new = nn.Linear(old.in_features, len(cls_list), bias=old.bias is not None).to(old.weight.device)
                new.weight.data.copy_(old.weight.data.index_select(0, idx))
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data.index_select(0, idx))
                model_obj.classifier = new
        except Exception:
            teacher_use = teacher

    if bool(kwargs.get("return_raw_selected", False)):
        print("[RDED-API] return_raw_selected=True: storing original raw images selected by RDED crop scores")

        x_s, y_s = select_raw_images_by_rded_score(
            x=x,
            y_cpu=y_cpu,
            cls_list=cls_list,
            model=teacher_use,
            input_size=input_size,
            num_crop=num_crop,
            factor=factor,
            mipc=mipc,
            per_class=per_class,
            seed=seed,
            device=device,
        )

        return x_s, y_s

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

            interaction_energy=bool(kwargs.get("interaction_energy", False)),
            interaction_lambda=float(kwargs.get("interaction_lambda", 0.0)),
            interaction_pool_mult=float(kwargs.get("interaction_pool_mult", 2.0)),
            interaction_temp=float(kwargs.get("interaction_temp", 2.0)),
            interaction_steps=int(kwargs.get("interaction_steps", 5)),
        )
        teacher_use_cpu = CpuLogitsWrapper(teacher_use)
        with torch.no_grad():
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