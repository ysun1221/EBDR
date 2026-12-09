# EBDR_CL/cl_utils/ebdr_adapter.py
from __future__ import annotations
from typing import Any, Callable, Dict, Optional, Tuple
import torch
from torch.utils.data import DataLoader, TensorDataset, IterableDataset

class EBDRDistiller:
    # cfg: dict of ebdr hyperparameters
    # backend: optional python callable implementing the ebdr entry point
    # gather: optional override for the batch size when loading original dataset into memory
    # ebdr root: optional absolute path to ebdr repo
    # main py rel: relative path to main.py inside ebdr root
    def __init__(self, cfg: Dict[str, Any], backend: Optional[Callable] = None,
                 gather_bs: Optional[int] = None, ebdr_root: Optional[str]=None, main_py_rel: str="main.py"):
        self.cfg = dict(cfg or {})
        if gather_bs is not None:
            self.cfg["gather_bs"] = gather_bs
        # Kept in the constructor for command-line compatibility. Synthesis is
        # internal now, so no repository path or sys.path mutation is needed.
        self.ebdr_root = ebdr_root
        self.backend = backend or self._resolve_backend()

    # distill dataset into small class balanced tensordataset
    # dataset: any pytorch dataset, dataset[i] -> (image_tensor, label)
    # per_class: target # of synthetic images per class
    # device: cuda, cpu or none
    # returns tensordataset(images, labels) on cpu, contiguous, ready for replay buffer
    def distill(
        self,
        dataset,
        per_class,
        device: Optional[str] = None,
        teacher_model: Optional[torch.nn.Module] = None,
        *,
        candidate_indices: Optional[dict[int, torch.Tensor]] = None,
    ) -> TensorDataset:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if teacher_model is not None:
            self.cfg["teacher_model"] = teacher_model
        print(f"[EBDR-ADAPTER] distill entry per_class={per_class} device={device}")
        x, y = self._gather(dataset, device)
        print(f"[EBDR-ADAPTER] gathered x={tuple(x.shape)} y={tuple(y.shape)}")

        if bool(self.cfg.get("debug", False)):
            print(f"[EBDR-ADAPTER] gathered x={tuple(x.shape)} y_counts={(y.bincount() if y.numel()>0 else {})}")

        if bool(self.cfg.get("identity", False)) or self.cfg.get("mode", "") == "identity":
            x_s, y_s = self._identity_distill(x, y, per_class, device)

        elif self.backend is not None:
            cfg = self.cfg
            if candidate_indices is not None:
                cfg = {**cfg, "candidate_indices": candidate_indices}
            if bool(self.cfg.get("debug", False)):
                try:
                    x_min = float(x.min())
                    x_max = float(x.max())
                    x_mean = float(x.mean())
                except Exception:
                    x_min = x_max = x_mean = None
                print(f"[EBDR-ADAPTER] backend entry grad_enabled={torch.is_grad_enabled()} x_req={x.requires_grad} y_req={y.requires_grad} x_stats(min={x_min}, max={x_max}, mean={x_mean}) device={x.device} dtype={x.dtype} per_class={per_class} cfg_keys={sorted(self.cfg.keys())}")
            with torch.enable_grad():
                x_s, y_s = self.backend(x, y, per_class, cfg, device)
            if bool(self.cfg.get("debug", False)):
                try:
                    xs_min = float(x_s.min())
                    xs_max = float(x_s.max())
                    xs_mean = float(x_s.mean())
                except Exception:
                    xs_min = xs_max = xs_mean = None
                if torch.is_tensor(y_s) and y_s.dim() == 1 and y_s.dtype in (torch.int64, torch.int32, torch.int16):
                    uniq, cnt = torch.unique(y_s.detach().cpu(), return_counts=True)
                    counts = {int(u): int(c) for u, c in zip(uniq, cnt)}
                else:
                    counts = "soft" if torch.is_tensor(y_s) and y_s.dim() == 2 else "unknown"
                print(f"[EBDR-ADAPTER] backend exit x_s_req={x_s.requires_grad} x_s_stats(min={xs_min}, max={xs_max}, mean={xs_mean}) device={x_s.device} dtype={x_s.dtype} shape={tuple(x_s.shape)} y_counts={counts}")
        else:
            raise RuntimeError(
                "The internal replay synthesis backend could not be loaded."
            )

        if bool(self.cfg.get("debug", False)):
            if torch.is_tensor(y_s) and y_s.dim() == 1 and y_s.dtype in (torch.int64, torch.int32, torch.int16):
                counts = [(int(c), int((y_s == c).sum())) for c in torch.unique(y_s)]
            else:
                counts = "soft" if torch.is_tensor(y_s) and y_s.dim() == 2 else "unknown"
            print("[EBDR-ADAPTER] out: x_s.shape={}, per-class counts={}".format(getattr(x_s, "shape", None), counts))

        x_out = x_s.detach().cpu().contiguous()
        y_out = y_s.detach().cpu().contiguous()
        if torch.is_tensor(y_out) and y_out.dim() == 2 and not y_out.dtype.is_floating_point:
            y_out = y_out.float()
        return TensorDataset(x_out, y_out)
    
    def _gather(self, dataset, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        identity = bool(self.cfg.get("identity", False)) or self.cfg.get("mode") == "identity"
        # The synthesis backend transfers only the crops it scores.
        gather_device = torch.device("cpu") if device.type == "cuda" and not identity else device
        non_blocking = gather_device.type != "cpu"

        if isinstance(dataset, DataLoader):
            loader = dataset

        else:
            loader = None
            for name in ("train_loader", "train_dataloader"):
                if hasattr(dataset, name):
                    cand = getattr(dataset, name)
                    if isinstance(cand, DataLoader):
                        loader = cand
                        break

            if loader is not None and hasattr(loader, "dataset") and hasattr(loader.dataset, "__len__"):
                dataset = loader.dataset
                loader = None

            if loader is None and (isinstance(dataset, IterableDataset) or not hasattr(dataset, "__len__")):
                raise TypeError(
                    "Adapter expects a map-style Dataset or a DataLoader. "
                    "Got an iterable/non-len dataset with no train_loader/train_dataloader to unwrap."
                )   

        if loader is None:
            bs = int(self.cfg.get("gather_bs", 256))
            num_workers = int(self.cfg.get("gather_workers", 0))
            loader = DataLoader(
                dataset,
                batch_size=bs,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(gather_device.type == "cuda"),
            )

        gather_limit = self.cfg.get("gather_limit", None)
        seen = 0

        xs, ys = [], []
        for batch in loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                xb = batch[0]
                yb = batch[1]
                if len(batch) >= 3 and torch.is_tensor(batch[2]) and torch.is_tensor(xb):
                    if batch[2].shape == xb.shape:
                        xb = batch[2]
            else:
                raise ValueError("Expected batches like (images, labels).")

            xb = xb.to(gather_device, non_blocking=non_blocking)
            if xb.dtype not in (torch.float16, torch.float32, torch.float64):
                xb = xb.float()
            yb = yb.to(device=gather_device, dtype=torch.long, non_blocking=non_blocking)

            xs.append(xb)
            ys.append(yb)

            if gather_limit is not None:
                seen += xb.shape[0]
                if seen >= int(gather_limit):
                    break

        x = torch.cat(xs, dim=0)
        y = torch.cat(ys, dim=0)

        if x.dim() != 4:
            raise ValueError(f"Expect images [N,C,H,W], got {tuple(x.shape)}")
        if y.dim() != 1 or y.shape[0] != x.shape[0]:
            raise ValueError("Labels must be [N] and match images")

        return x, y

    def _identity_distill(self, x: torch.Tensor, y: torch.Tensor, per_class: int,
                           device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Debug/ablation path: skip any EBDR backend and just subsample real images
        to hit the per-class target. This should behave like a plain ER-style buffer
        refill and is useful to isolate adapter/loader bugs.
        """
        classes = torch.unique(y).tolist()
        g = torch.Generator(device=device).manual_seed(int(self.cfg.get("seed", 1)))
        out_x, out_y = [], []
        for c in classes:
            idx = (y == c).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            take = idx if idx.numel() <= per_class else idx[torch.randperm(idx.numel(), generator=g, device=device)[:per_class]]
            out_x.append(x[take])
            out_y.append(y[take])
        if out_x:
            x_s = torch.cat(out_x, dim=0)
            y_s = torch.cat(out_y, dim=0)
        else:
            x_s = x[:min(per_class * max(1, len(classes)), x.shape[0])]
            y_s = y[:x_s.shape[0]]
        return x_s, y_s

    
    def _resolve_backend(self) -> Optional[Callable]:
        from cl_utils.replay_synthesis import distill_dataset

        return self._wrap_backend(distill_dataset)


        
    def _wrap_backend(self, fn: Callable) -> Callable:
        def call(x, y, per_class, cfg, device):
            print("[EBDR-ADAPTER] grad_enabled_at_backend_entry =", torch.is_grad_enabled())
            extra = {}
            for k in (
                "interaction_energy",
                "interaction_lambda",
                "interaction_pool_mult",
                "interaction_temp",
                "interaction_steps",
                "teacher_ckpt",
                "arch_name",
                "model_name",
                "teacher_arch",
                "dataset_name",
                "dataset",
                "subset",
                "nclass",
                "input_size",
                "debug",
                "full",
                "factor",
                "num_crop",
                "mipc",
                "select_strategy",
                "purity_filter",
                "use_soft_labels",
                "kd_temp",
                "selector_bs",
                "teacher_model",
                "return_raw_selected",
                "candidate_indices",
            ):
                if k in cfg:
                    extra[k] = cfg[k]
            if "purity_filter" in cfg:
                extra["purity_filter"] = cfg["purity_filter"]
            return fn(
                x, y,
                per_class=per_class,
                iters=cfg.get("iters", 500),
                lr=cfg.get("lr", 0.1),
                augment=cfg.get("augment", True),
                seed=cfg.get("seed", 1),
                device=device,
                **extra,
            )
        return call
    
        