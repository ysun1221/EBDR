from typing import Optional
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as thmodels
from torchvision.models._api import WeightsEnum
from torch.hub import load_state_dict_from_url

from synthesize.models import ConvNet

#new
import timm


def _resolve_device(
    device: Optional[torch.device],
    tensor: Optional[torch.Tensor] = None,
    model: Optional[nn.Module] = None,
) -> torch.device:
    if device is not None:
        return torch.device(device)
    if tensor is not None:
        return tensor.device
    if model is not None:
        params = [p for p in model.parameters() if p is not None]
        if params:
            return params[0].device
    return torch.device("cpu")

def fit_teacher_input(model, x, out_size):
    m = model.module if hasattr(model, "module") else model
    if hasattr(m, "patch_embed") and hasattr(m.patch_embed, "img_size"):
        H = int(m.patch_embed.img_size[0])
        if x.shape[-1] != H or x.shape[-2] != H:
            return F.interpolate(x, size=(H, H), mode="bilinear", align_corners=False)
        return x
    return pad(x, out_size)


def pad(input_tensor, target_height, target_width=None):
    if target_width is None:
        target_width = target_height
    vertical_padding = target_height - input_tensor.size(2)
    horizontal_padding = target_width - input_tensor.size(3)

    top_padding = vertical_padding // 2
    bottom_padding = vertical_padding - top_padding
    left_padding = horizontal_padding // 2
    right_padding = horizontal_padding - left_padding

    padded_tensor = F.pad(
        input_tensor, (left_padding, right_padding, top_padding, bottom_padding)
    )

    return padded_tensor


def batched_forward(model, tensor, batch_size, device: Optional[torch.device] = None):
    device = _resolve_device(device, tensor, model)
    total_samples = tensor.size(0)
    all_outputs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            batch_data = tensor[i : min(i + batch_size, total_samples)].to(
                device, non_blocking=True
            )
            output = model(batch_data)
            all_outputs.append(output)
    final_output = torch.cat(all_outputs, dim=0)
    return final_output


class MultiRandomCrop(torch.nn.Module):
    def __init__(self, num_crop=5, size=224, factor=2):
        super().__init__()
        self.num_crop = num_crop
        self.size = size
        self.factor = factor

    def forward(self, image):
        cropper = transforms.RandomResizedCrop(
            self.size // self.factor,
            ratio=(1, 1),
            antialias=True,
        )
        patches = []
        for _ in range(self.num_crop):
            patches.append(cropper(image))
        return torch.stack(patches, 0)

    def __repr__(self) -> str:
        detail = f"(num_crop={self.num_crop}, size={self.size})"
        return f"{self.__class__.__name__}{detail}"


normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

denormalize = transforms.Compose(
    [
        transforms.Normalize(
            mean=[0.0, 0.0, 0.0], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
        ),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1.0, 1.0, 1.0]),
    ]
)


def get_state_dict(self, *args, **kwargs):
    kwargs.pop("check_hash")
    return load_state_dict_from_url(self.url, *args, **kwargs)


WeightsEnum.get_state_dict = get_state_dict


def cross_entropy(y_pre, y):
    y_pre = F.softmax(y_pre, dim=1)
    return (-torch.log(y_pre.gather(1, y.view(-1, 1))))[:, 0]


def selector(
    n,
    model,
    images,
    labels,
    size,
    m=5,
    device: Optional[torch.device] = None,
    batch_size: Optional[int] = None,
):
    with torch.no_grad():
        device = _resolve_device(device, images, model)
        images = images.to(device, non_blocking=True)
        if images.dim() != 5:
            raise ValueError(
                f"selector expects images [mipc, m, 3, H, W], got {tuple(images.shape)}"
            )
        s = images.shape

        images = images.permute(1, 0, 2, 3, 4)
        images = images.reshape(s[0] * s[1], s[2], s[3], s[4])

        labels = labels.repeat(m).to(device, non_blocking=True)

        batch_size_eff = batch_size or s[0]
        #preds = batched_forward(
        #    model, pad(images, size), batch_size_eff, device=device
        #)

        preds = batched_forward(model, fit_teacher_input(model, images, size), batch_size_eff, device=device)


        dist = cross_entropy(preds, labels)

        dist = dist.reshape(m, s[0])

        index = torch.argmin(dist, 0)
        dist = dist[index, torch.arange(s[0])]

        sa = images.shape
        images = images.reshape(m, s[0], sa[1], sa[2], sa[3])
        images = images[index, torch.arange(s[0])]

    indices = torch.argsort(dist, descending=False)[:n]
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return images[indices].detach()


def mix_images(input_img, out_size, factor, n):
    s = out_size // factor
    remained = out_size % factor
    k = 0
    mixed_images = torch.zeros(
        (n, input_img.shape[1], out_size, out_size),
        requires_grad=False,
        dtype=input_img.dtype,
        device=input_img.device,
    )
    h_loc = 0
    for i in range(factor):
        h_r = s + 1 if i < remained else s
        w_loc = 0
        for j in range(factor):
            w_r = s + 1 if j < remained else s
            img_part = F.interpolate(
                input_img[k * n : (k + 1) * n], size=(h_r, w_r)
            )

            mixed_images[
                0:n,
                :,
                h_loc : h_loc + h_r,
                w_loc : w_loc + w_r,
            ] = img_part
            w_loc += w_r
            k += 1
        h_loc += h_r
    return mixed_images


def load_model(model_name="resnet18", dataset="cifar10", pretrained=True, classes=[]):
    def _apply_cifar_stem(model):
        if hasattr(model, "conv1"):
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
            )
        if hasattr(model, "maxpool"):
            model.maxpool = nn.Identity()
        return model

    def get_model(model_name="resnet18"):
        if "conv" in model_name:
            if dataset in ["cifar10", "cifar100"]:
                size = 32
            elif dataset == "tinyimagenet":
                size = 64
            elif dataset in ["imagenet-nette", "imagenet-woof", "imagenet-100"]:
                size = 128
            else:
                size = 224

            nclass = len(classes)

            model = ConvNet(
                num_classes=nclass,
                net_norm="batch",
                net_act="relu",
                net_pooling="avgpooling",
                net_depth=int(model_name[-1]),
                net_width=128,
                channel=3,
                im_size=(size, size),
            )
        elif model_name == "resnet18_modified":
            model = thmodels.__dict__["resnet18"](pretrained=False)
            model = _apply_cifar_stem(model)
        elif model_name == "resnet101_modified":
            model = thmodels.__dict__["resnet101"](pretrained=False)
            model = _apply_cifar_stem(model)
        elif model_name in ["vit_base_patch16_224", "vit_b16_224"]:
            nclass = len(classes)
            model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=nclass)

        else:
            model = thmodels.__dict__[model_name](pretrained=False)
            if dataset in ["cifar10", "cifar100"] and model_name.startswith("resnet"):
                model = _apply_cifar_stem(model)

        return model

    def pruning_classifier(model=None, classes=[]):
        try:
            model_named_parameters = [name for name, x in model.named_parameters()]
            for name, x in model.named_parameters():
                if (
                    name == model_named_parameters[-1]
                    or name == model_named_parameters[-2]
                ):
                    x.data = x[classes]
        except Exception:
            print("ERROR in changing the number of classes.")

        return model

    def _load_checkpoint(path: str) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if "model" in ckpt:
                return ckpt["model"]
            if "model_state" in ckpt:
                return ckpt["model_state"]
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                return ckpt
        return ckpt

    model = get_model(model_name)
    model = pruning_classifier(model, classes)
    if pretrained:
        if dataset in [
            "imagenet-100",
            "imagenet-10",
            "imagenet-nette",
            "imagenet-woof",
            "tinyimagenet",
            "cifar10",
            "cifar100",
            "imagenet-r"
        ]:
            ckpt_candidates = [
                f"./data/pretrain_models/{dataset}_{model_name}.pth",
                f"./teacher_checkpoints/{dataset}_{model_name}.pth",
                f"./teachers_convnet/{dataset}_{model_name}.pth",
            ]
            ckpt_path = next((p for p in ckpt_candidates if os.path.exists(p)), None)
            if ckpt_path is None:
                raise FileNotFoundError(
                    f"No teacher checkpoint found for {dataset}/{model_name}. "
                    f"Looked in: {ckpt_candidates}"
                )
            print(f"[RDED-UTILS] loading checkpoint: {ckpt_path}")
            state_dict = _load_checkpoint(ckpt_path)
            model.load_state_dict(state_dict)
        elif dataset in ["imagenet-1k"]:
            if model_name == "efficientNet-b0":
                def get_state_dict(self, *args, **kwargs):
                    kwargs.pop("check_hash")
                    return load_state_dict_from_url(self.url, *args, **kwargs)

                WeightsEnum.get_state_dict = get_state_dict
            model = thmodels.__dict__[model_name](pretrained=True)

    return model
