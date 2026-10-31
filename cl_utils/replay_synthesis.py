from __future__ import annotations

from argparse import Namespace
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torchvision import models as torchvision_models
from torchvision.datasets import ImageFolder as TorchvisionImageFolder


class FixedClassImageFolder(TorchvisionImageFolder):
    """Read an exact number of images from explicitly numbered class folders."""

    def __init__(
        self,
        class_ids: Sequence[int],
        images_per_class: int,
        *,
        keep_in_memory: bool = False,
        randomize_files: bool = False,
        **dataset_options: Any,
    ) -> None:
        super().__init__(**dataset_options)
        self.keep_in_memory = keep_in_memory
        self.image_paths = []
        self.targets = []
        self.samples = []

        for local_label, class_id in enumerate(class_ids):
            class_directory = Path(self.root) / f"{int(class_id):05d}"
            filenames = os.listdir(class_directory)
            if randomize_files:
                random.shuffle(filenames)
            for filename in filenames[:images_per_class]:
                image_path = str(class_directory / filename)
                self.image_paths.append(image_path)
                self.targets.append(local_label)
                if self.keep_in_memory:
                    self.samples.append(self.loader(image_path))

    def __getitem__(self, index: int):
        image = self.samples[index] if self.keep_in_memory else self.loader(self.image_paths[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]

    def __len__(self) -> int:
        return len(self.targets)


class MultiRandomCrop(nn.Module):
    def __init__(self, num_crop: int = 5, size: int = 224, factor: int = 2) -> None:
        super().__init__()
        self.num_crop = num_crop
        self.size = size
        self.factor = factor

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        cropper = transforms.RandomResizedCrop(
            self.size // self.factor,
            ratio=(1, 1),
            antialias=True,
        )
        return torch.stack([cropper(image) for _ in range(self.num_crop)], dim=0)


NORMALIZE_IMAGENET = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
DENORMALIZE_IMAGENET = transforms.Compose(
    [
        transforms.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
        ),
        transforms.Normalize(
            mean=[-0.485, -0.456, -0.406],
            std=[1.0, 1.0, 1.0],
        ),
    ]
)


def _model_device(
    requested_device: Optional[torch.device],
    tensor: Optional[torch.Tensor] = None,
    model: Optional[nn.Module] = None,
) -> torch.device:
    if requested_device is not None:
        return torch.device(requested_device)
    if tensor is not None:
        return tensor.device
    if model is not None:
        first_parameter = next(model.parameters(), None)
        if first_parameter is not None:
            return first_parameter.device
    return torch.device("cpu")


def _fit_teacher_input(model: nn.Module, images: torch.Tensor, output_size: int) -> torch.Tensor:
    base_model = model.module if hasattr(model, "module") else model
    if hasattr(base_model, "patch_embed") and hasattr(base_model.patch_embed, "img_size"):
        teacher_size = int(base_model.patch_embed.img_size[0])
        if images.shape[-2:] != (teacher_size, teacher_size):
            return F.interpolate(
                images,
                size=(teacher_size, teacher_size),
                mode="bilinear",
                align_corners=False,
            )
        return images
    return _pad_to_size(images, output_size)


def _pad_to_size(
    images: torch.Tensor,
    target_height: int,
    target_width: Optional[int] = None,
) -> torch.Tensor:
    target_width = target_height if target_width is None else target_width
    vertical_padding = target_height - images.size(2)
    horizontal_padding = target_width - images.size(3)
    top_padding = vertical_padding // 2
    bottom_padding = vertical_padding - top_padding
    left_padding = horizontal_padding // 2
    right_padding = horizontal_padding - left_padding
    return F.pad(images, (left_padding, right_padding, top_padding, bottom_padding))


def _batched_forward(
    model: nn.Module,
    images: torch.Tensor,
    batch_size: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    execution_device = _model_device(device, images, model)
    predictions = []
    model.eval()
    with torch.no_grad():
        for start_index in range(0, images.size(0), batch_size):
            image_batch = images[start_index : start_index + batch_size].to(
                execution_device,
                non_blocking=True,
            )
            predictions.append(model(image_batch))
    return torch.cat(predictions, dim=0)


def _per_sample_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probabilities = F.softmax(logits, dim=1)
    return -torch.log(probabilities.gather(1, labels.view(-1, 1)))[:, 0]


def selector(
    selection_count: int,
    model: nn.Module,
    crop_batches: torch.Tensor,
    labels: torch.Tensor,
    input_size: int,
    m: int = 5,
    device: Optional[torch.device] = None,
    batch_size: Optional[int] = None,
) -> torch.Tensor:
    with torch.no_grad():
        execution_device = _model_device(device, crop_batches, model)
        crop_batches = crop_batches.to(execution_device, non_blocking=True)
        if crop_batches.dim() != 5:
            raise ValueError(
                "selector expects images [mipc, m, 3, H, W], "
                f"got {tuple(crop_batches.shape)}"
            )

        original_shape = crop_batches.shape
        flattened_crops = crop_batches.permute(1, 0, 2, 3, 4).reshape(
            original_shape[0] * original_shape[1],
            original_shape[2],
            original_shape[3],
            original_shape[4],
        )
        repeated_labels = labels.repeat(m).to(execution_device, non_blocking=True)
        effective_batch_size = batch_size or original_shape[0]
        predictions = _batched_forward(
            model,
            _fit_teacher_input(model, flattened_crops, input_size),
            effective_batch_size,
            device=execution_device,
        )
        crop_losses = _pace_cp_energy(predictions, repeated_labels).reshape(
            m,
            original_shape[0],
        )
        best_crop_indices = torch.argmin(crop_losses, dim=0)
        best_losses = crop_losses[best_crop_indices, torch.arange(original_shape[0])]
        reshaped_crops = flattened_crops.reshape(
            m,
            original_shape[0],
            flattened_crops.shape[1],
            flattened_crops.shape[2],
            flattened_crops.shape[3],
        )
        best_crops = reshaped_crops[best_crop_indices, torch.arange(original_shape[0])]

    selected_indices = torch.argsort(best_losses)[:selection_count]
    if execution_device.type == "cuda":
        torch.cuda.empty_cache()
    return best_crops[selected_indices].detach()


def mix_images(
    selected_patches: torch.Tensor,
    output_size: int,
    grid_factor: int,
    image_count: int,
) -> torch.Tensor:
    base_patch_size = output_size // grid_factor
    remainder = output_size % grid_factor
    mixed_images = torch.zeros(
        (image_count, selected_patches.shape[1], output_size, output_size),
        requires_grad=False,
        dtype=selected_patches.dtype,
        device=selected_patches.device,
    )
    patch_index = 0
    top = 0
    for row_index in range(grid_factor):
        patch_height = base_patch_size + (1 if row_index < remainder else 0)
        left = 0
        for column_index in range(grid_factor):
            patch_width = base_patch_size + (1 if column_index < remainder else 0)
            resized_patches = F.interpolate(
                selected_patches[patch_index * image_count : (patch_index + 1) * image_count],
                size=(patch_height, patch_width),
            )
            mixed_images[
                :image_count,
                :,
                top : top + patch_height,
                left : left + patch_width,
            ] = resized_patches
            left += patch_width
            patch_index += 1
        top += patch_height
    return mixed_images


class ShufflePatches(nn.Module):
    def __init__(self, factor: int) -> None:
        super().__init__()
        self.factor = factor

    @staticmethod
    def _shuffle_axis(image: torch.Tensor, factor: int) -> torch.Tensor:
        _, width = image.shape[1:]
        patch_width = width // factor
        patches = []
        for patch_index in range(factor):
            start = patch_index * patch_width
            stop = start + patch_width if patch_index != factor - 1 else None
            patches.append(image[..., start:stop])
        random.shuffle(patches)
        return torch.cat(patches, dim=-1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        shuffled = self._shuffle_axis(image, self.factor)
        shuffled = shuffled.permute(0, 2, 1)
        shuffled = self._shuffle_axis(shuffled, self.factor)
        return shuffled.permute(0, 2, 1)


class ConvNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        net_norm: str = "batch",
        net_depth: int = 3,
        net_width: int = 128,
        channel: int = 3,
        net_act: str = "relu",
        net_pooling: str = "avgpooling",
        im_size: Tuple[int, int] = (32, 32),
    ) -> None:
        super().__init__()
        activations = {
            "sigmoid": nn.Sigmoid(),
            "relu": nn.ReLU(),
            "leakyrelu": nn.LeakyReLU(negative_slope=0.01),
        }
        pooling_layers = {
            "maxpooling": nn.MaxPool2d(kernel_size=2, stride=2),
            "avgpooling": nn.AvgPool2d(kernel_size=2, stride=2),
            "none": None,
        }
        if net_act not in activations:
            raise ValueError(f"Unknown activation: {net_act}")
        if net_pooling not in pooling_layers:
            raise ValueError(f"Unknown pooling mode: {net_pooling}")

        self.depth = net_depth
        self.net_norm = net_norm
        self.net_pooling = net_pooling
        self.activation = activations[net_act]
        self.pooling = pooling_layers[net_pooling]
        self.layers, feature_shape = self._make_layers(
            channel,
            net_width,
            net_depth,
            net_norm,
            net_pooling,
            im_size,
        )
        feature_count = feature_shape[0] * feature_shape[1] * feature_shape[2]
        self.classifier = nn.Linear(feature_count, num_classes)

    @staticmethod
    def _normalization_layer(net_norm: str, feature_shape: Sequence[int]):
        if net_norm == "batch":
            return nn.BatchNorm2d(feature_shape[0], affine=True)
        if net_norm == "layer":
            return nn.LayerNorm(feature_shape, elementwise_affine=True)
        if net_norm == "instance":
            return nn.GroupNorm(feature_shape[0], feature_shape[0], affine=True)
        if net_norm == "group":
            return nn.GroupNorm(4, feature_shape[0], affine=True)
        if net_norm == "none":
            return None
        raise ValueError(f"Unknown normalization: {net_norm}")

    def _make_layers(
        self,
        input_channels: int,
        width: int,
        depth: int,
        normalization: str,
        pooling: str,
        image_size: Tuple[int, int],
    ):
        if image_size[0] == 28:
            image_size = (32, 32)
        feature_shape = [input_channels, image_size[0], image_size[1]]
        layers = {"conv": [], "norm": [], "act": [], "pool": []}
        current_channels = input_channels
        for layer_index in range(depth):
            layers["conv"].append(
                nn.Conv2d(
                    current_channels,
                    width,
                    kernel_size=3,
                    padding=3 if input_channels == 1 and layer_index == 0 else 1,
                )
            )
            feature_shape[0] = width
            if normalization != "none":
                layers["norm"].append(self._normalization_layer(normalization, feature_shape))
            layers["act"].append(self.activation)
            current_channels = width
            if pooling != "none":
                layers["pool"].append(self.pooling)
                feature_shape[1] //= 2
                feature_shape[2] //= 2
        return nn.ModuleDict({name: nn.ModuleList(items) for name, items in layers.items()}), feature_shape

    def forward(self, images: torch.Tensor, return_features: bool = False):
        features = images
        for layer_index in range(self.depth):
            features = self.layers["conv"][layer_index](features)
            if self.layers["norm"]:
                features = self.layers["norm"][layer_index](features)
            features = self.layers["act"][layer_index](features)
            if self.layers["pool"]:
                features = self.layers["pool"][layer_index](features)
        flattened_features = features.reshape(features.shape[0], -1)
        logits = self.classifier(flattened_features)
        return (logits, flattened_features) if return_features else logits


def load_model(
    model_name: str = "resnet18",
    dataset: str = "cifar10",
    pretrained: bool = True,
    classes: Optional[Sequence[int]] = None,
) -> nn.Module:
    class_ids = list(classes or [])
    factory_name = {
        "efficientNet-b0": "efficientnet_b0",
    }.get(model_name, model_name)

    def apply_cifar_stem(model: nn.Module) -> nn.Module:
        if hasattr(model, "conv1"):
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if hasattr(model, "maxpool"):
            model.maxpool = nn.Identity()
        return model

    if "conv" in model_name:
        image_size = 32 if dataset in {"cifar10", "cifar100"} else 64 if dataset == "tinyimagenet" else 128 if dataset in {"imagenet-nette", "imagenet-woof", "imagenet-100"} else 224
        model = ConvNet(
            num_classes=len(class_ids),
            net_norm="batch",
            net_act="relu",
            net_pooling="avgpooling",
            net_depth=int(model_name[-1]),
            net_width=128,
            channel=3,
            im_size=(image_size, image_size),
        )
    elif model_name == "resnet18_modified":
        model = apply_cifar_stem(torchvision_models.resnet18(weights=None))
    elif model_name == "resnet101_modified":
        model = apply_cifar_stem(torchvision_models.resnet101(weights=None))
    elif model_name in {"vit_base_patch16_224", "vit_b16_224"}:
        import timm

        model = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=len(class_ids),
        )
    else:
        model = torchvision_models.__dict__[factory_name](weights=None)
        if dataset in {"cifar10", "cifar100"} and model_name.startswith("resnet"):
            model = apply_cifar_stem(model)

    try:
        parameter_names = [name for name, _ in model.named_parameters()]
        for parameter_name, parameter in model.named_parameters():
            if parameter_name in parameter_names[-2:]:
                parameter.data = parameter[class_ids]
    except Exception:
        print("ERROR in changing the number of classes.")

    if not pretrained:
        return model

    checkpoint_datasets = {
        "imagenet-100",
        "imagenet-10",
        "imagenet-nette",
        "imagenet-woof",
        "tinyimagenet",
        "cifar10",
        "cifar100",
        "imagenet-r",
    }
    if dataset in checkpoint_datasets:
        checkpoint_candidates = [
            f"./data/pretrain_models/{dataset}_{model_name}.pth",
            f"./teacher_checkpoints/{dataset}_{model_name}.pth",
            f"./teachers_convnet/{dataset}_{model_name}.pth",
        ]
        checkpoint_path = next((path for path in checkpoint_candidates if os.path.exists(path)), None)
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"No teacher checkpoint found for {dataset}/{model_name}. "
                f"Looked in: {checkpoint_candidates}"
            )
        print(f"[RDED-SYNTHESIS] loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            checkpoint = checkpoint.get("model", checkpoint.get("model_state", checkpoint))
        model.load_state_dict(checkpoint)
    elif dataset in {"imagenet-1k", "imagenet1k"}:
        weights_enum = torchvision_models.get_model_weights(factory_name)
        model = torchvision_models.get_model(factory_name, weights=weights_enum.DEFAULT)
    return model

def _save_synthetic_images(options: Namespace, images: torch.Tensor, local_label: int) -> None:
    class_directory = Path(options.syn_data_path) / f"{local_label:05d}"
    class_directory.mkdir(parents=True, exist_ok=True)
    for image_index, image in enumerate(images):
        output_path = class_directory / f"class{local_label:05d}_id{image_index:05d}.jpg"
        image_array = image.detach().cpu().numpy().transpose((1, 2, 0))
        Image.fromarray((image_array * 255).astype(np.uint8)).save(output_path)


def _synthesize_images(options: Namespace, teacher: nn.Module, device: torch.device) -> None:
    candidate_dataset = FixedClassImageFolder(
        class_ids=options.classes,
        images_per_class=options.mipc,
        randomize_files=True,
        root=options.train_dir,
        transform=None,
    )
    candidate_dataset.transform = transforms.Compose([
        transforms.ToTensor(),
        MultiRandomCrop(
            num_crop=options.num_crop,
            size=options.input_size,
            factor=options.factor,
        ),
        NORMALIZE_IMAGENET,
    ])

    candidate_loader = torch.utils.data.DataLoader(
        candidate_dataset,
        batch_size=options.mipc,
        shuffle=False,
        num_workers=options.workers,
        pin_memory=False,
    )

    for local_label, (candidate_crops, candidate_labels) in enumerate(tqdm(candidate_loader)):
        selection_count = options.ipc * options.factor**2

        if bool(getattr(options, "interaction_energy", False)) and float(getattr(options, "interaction_lambda", 0.0)) > 0:
            selected_patches = selector_with_interaction(
                selection_count,
                teacher,
                candidate_crops,
                candidate_labels,
                options.input_size,
                m=options.num_crop,
                device=device,
                factor=options.factor,
                interaction_lambda=float(getattr(options, "interaction_lambda", 0.005)),
                pool_mult=float(getattr(options, "interaction_pool_mult", 2.0)),
                temp=float(getattr(options, "interaction_temp", 2.0)),
                steps=int(getattr(options, "interaction_steps", 5)),
            )
        else:
            selected_patches = selector(
                selection_count,
                teacher,
                candidate_crops,
                candidate_labels,
                options.input_size,
                m=options.num_crop,
                device=device,
            )
        synthetic_images = mix_images(
            selected_patches,
            options.input_size,
            options.factor,
            options.ipc,
        )
        _save_synthetic_images(
            options,
            DENORMALIZE_IMAGENET(synthetic_images),
            local_label,
        )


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
        NORMALIZE_IMAGENET,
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
        with torch.no_grad():
            _synthesize_images(args, teacher=teacher_use, device=torch.device("cuda"))

        syn_classes = list(range(len(cls_list)))
        syn_ds = FixedClassImageFolder(
            class_ids=syn_classes,
            images_per_class=per_class,
            keep_in_memory=True,
            randomize_files=False,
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

# PACE_CP_SOFT_V2
_pace_cp_state = None

_pace_cp_original_ce = globals().get(
    "_per_sample_cross_entropy",
    lambda logits, labels: F.cross_entropy(
        logits, labels, reduction="none"
    ),
)

def _pace_cp_energy(logits, labels, *args, **kwargs):
    state = _pace_cp_state
    if state is None:
        return _pace_cp_original_ce(logits, labels)

    import math

    probs = torch.softmax(logits.float(), dim=1)
    labels = labels.to(logits.device).long().reshape(-1)
    n, m = state["n"], state["m"]

    if logits.shape[0] != n * m or labels.numel() != n * m:
        raise RuntimeError("CP selector shape mismatch")

    true_score = 1.0 - probs.gather(
        1, labels[:, None]
    ).squeeze(1)

    cal_n = min(
        max(1, int(n * state["fraction"])),
        n - state["count"],
    )
    if cal_n < 2:
        raise RuntimeError(
            "CP requires at least 2 calibration images "
            "beyond the patch quota. Increase --ebdr_mipc."
        )

    gen = torch.Generator().manual_seed(
        state["seed"] + state["call"]
    )
    cal_ids = torch.randperm(
        n, generator=gen
    )[:cal_n].to(logits.device)

    crop_ids = torch.randint(
        m, (cal_n,), generator=gen
    ).to(logits.device)

    # Existing selector uses crop-major ordering: [m, n].
    cal_scores = true_score.reshape(m, n)[crop_ids, cal_ids]
    rank = math.ceil((cal_n + 1) * (1.0 - state["alpha"]))

    if rank > cal_n:
        q = cal_scores.new_tensor(float("inf"))
    else:
        q = torch.kthvalue(cal_scores, max(1, rank)).values

    prediction_sets = (1.0 - probs) <= q
    covered = prediction_sets.gather(
        1, labels[:, None]
    ).squeeze(1)
    sizes = prediction_sets.sum(dim=1).float()

    ambiguity = (
        (sizes - 1).clamp_min(0)
        / max(1, probs.shape[1] - 1)
    )
    penalty = (~covered).float() + ambiguity
    energy = true_score + state["weight"] * penalty
    energy = energy.reshape(m, n)

    # Reserve entire source images for calibration.
    energy[:, cal_ids] = float("inf")
    valid = torch.ones(
        n, dtype=torch.bool, device=logits.device
    )
    valid[cal_ids] = False

    columns = torch.arange(n, device=logits.device)
    best = energy.argmin(dim=0)
    best_values = energy[best, columns]
    chosen = best_values.argsort()[:state["count"]]
    chosen_flat = best[chosen] * n + chosen

    baseline = true_score.reshape(m, n).min(dim=0).values
    baseline[cal_ids] = float("inf")
    baseline_chosen = baseline.argsort()[:state["count"]]
    changed = 1.0 - torch.isin(
        chosen, baseline_chosen
    ).float().mean().item()

    state["stats"].append((
        cal_n,
        q.item(),
        covered.reshape(m, n)[:, valid].float().mean().item(),
        sizes.reshape(m, n)[:, valid].mean().item(),
        covered[chosen_flat].float().mean().item(),
        changed,
    ))
    return energy.reshape(-1)


_pace_cp_original_selector = selector
_pace_cp_original_distill = distill_dataset


def selector(*args, **kwargs):
    import inspect

    if _pace_cp_state is not None:
        bound = inspect.signature(
            _pace_cp_original_selector
        ).bind(*args, **kwargs)
        bound.apply_defaults()
        crops = bound.arguments["crop_batches"]
        _pace_cp_state.update(
            n=int(crops.shape[0]),
            m=int(crops.shape[1]),
            count=int(bound.arguments["selection_count"]),
        )
        _pace_cp_state["call"] += 1

    return _pace_cp_original_selector(*args, **kwargs)


def distill_dataset(*args, **kwargs):
    global _pace_cp_state
    import inspect

    enabled = bool(kwargs.pop("cp_soft", False))
    alpha = float(kwargs.pop("cp_alpha", 0.1))
    weight = float(kwargs.pop("cp_weight", 0.5))
    fraction = float(kwargs.pop("cp_cal_fraction", 0.2))

    if not enabled:
        return _pace_cp_original_distill(*args, **kwargs)

    if not (0 < alpha < 1 and 0 < fraction < 1 and weight > 0):
        raise ValueError(
            "CP requires 0<alpha,fraction<1 and weight>0"
        )

    if (
        kwargs.get("return_raw_selected", False)
        or kwargs.get("interaction_energy", False)
        or kwargs.get("cp_unary", False)
    ):
        raise ValueError(
            "Use composite storage, interaction_energy=0 "
            "and disable older cp_unary."
        )

    bound = inspect.signature(
        _pace_cp_original_distill
    ).bind(*args, **kwargs)
    bound.apply_defaults()

    previous = _pace_cp_state
    _pace_cp_state = dict(
        alpha=alpha,
        weight=weight,
        fraction=fraction,
        seed=int(bound.arguments.get("seed", 1)),
        call=0,
        stats=[],
    )

    print(
        f"[EBDR-CP-SOFT] active=1 alpha={alpha} "
        f"weight={weight} cal_fraction={fraction}",
        flush=True,
    )

    try:
        result = _pace_cp_original_distill(*args, **kwargs)
        stats = _pace_cp_state["stats"]

        if not stats:
            raise RuntimeError(
                "CP enabled but patch selector was never reached"
            )

        count = len(stats)
        avg = [
            sum(row[i] for row in stats) / count
            for i in range(6)
        ]

        print(
            f"[EBDR-CP-SUMMARY] classes={count} "
            f"cal_n_mean={avg[0]:.1f} "
            f"q_mean={avg[1]:.4f} "
            f"candidate_label_in_set={avg[2]:.3f} "
            f"set_size={avg[3]:.2f} "
            f"selected_label_in_set={avg[4]:.3f} "
            f"selection_changed={avg[5]:.3f}",
            flush=True,
        )
        return result
    finally:
        _pace_cp_state = previous
