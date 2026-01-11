# RDED_CL/cl_utils/rded-adapter.py
from __future__ import annotations
from typing import Any, Callable, Dict, Optional, Tuple
import os, sys, tempfile, subprocess, json, importlib
import torch
from torch.utils.data import DataLoader, TensorDataset, IterableDataset
from pathlib import Path

class RDEDDistiller:
    # cfg: dict of rded hyperparameters
    # backend: optional python callable implementing the rded entry point
    # gather: optional override for the batch size when loading original dataset into memory
    # rded root: optional absolute path to rded repo
    # main py rel: relative path to main.py inside rded root
    def __init__(self, cfg: Dict[str, Any], backend: Optional[Callable] = None,
                 gather_bs: Optional[int] = None, rded_root: Optional[str]=None, main_py_rel: str="main.py"):
        self.cfg = dict(cfg or {})
        if gather_bs is not None:
            self.cfg["gather_bs"] = gather_bs
        self.rded_root = Path(
            rded_root or os.environ.get("RDED_ROOT", "")
        ).resolve() if (rded_root or os.environ.get("RDED_ROOT")) else None
        self.main_py_rel = main_py_rel
        if self.rded_root is not None:
            for extra in (self.rded_root, self.rded_root / "RDED"):
                if extra.exists():
                    ep = extra.as_posix()
                    if ep not in sys.path:
                        sys.path.insert(0, ep)
        self.backend = backend or self._resolve_backend()

    # distill dataset into small class balanced tensordataset
    # dataset: any pytorch dataset, dataset[i] -> (image_tensor, label)
    # per_class: target # of synthetic images per class
    # device: cuda, cpu or none
    # returns tensordataset(images, labels) on cpu, contiguous, ready for replay buffer
    def distill(self, dataset, per_class, device: Optional[str]=None) -> TensorDataset:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"[RDED-ADAPTER] distill entry per_class={per_class} device={device}")
        x, y = self._gather(dataset, device)
        print(f"[RDED-ADAPTER] gathered x={tuple(x.shape)} y={tuple(y.shape)}")

        if bool(self.cfg.get("debug", False)):
            print(f"[RDED-ADAPTER] gathered x={tuple(x.shape)} y_counts={(y.bincount() if y.numel()>0 else {})}")

        if bool(self.cfg.get("identity", False)) or self.cfg.get("mode", "") == "identity":
            x_s, y_s = self._identity_distill(x, y, per_class, device)

        elif self.backend is not None:
            if bool(self.cfg.get("debug", False)):
                try:
                    x_min = float(x.min())
                    x_max = float(x.max())
                    x_mean = float(x.mean())
                except Exception:
                    x_min = x_max = x_mean = None
                print(f"[RDED-ADAPTER] backend entry grad_enabled={torch.is_grad_enabled()} x_req={x.requires_grad} y_req={y.requires_grad} x_stats(min={x_min}, max={x_max}, mean={x_mean}) device={x.device} dtype={x.dtype} per_class={per_class} cfg_keys={sorted(self.cfg.keys())}")
            with torch.enable_grad():
                x_s, y_s = self.backend(x, y, per_class, self.cfg, device)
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
                print(f"[RDED-ADAPTER] backend exit x_s_req={x_s.requires_grad} x_s_stats(min={xs_min}, max={xs_max}, mean={xs_mean}) device={x_s.device} dtype={x_s.dtype} shape={tuple(x_s.shape)} y_counts={counts}")
        else:
            print(f"[RDED-ADAPTER] per_class={per_class}, "
                    f"x.shape={getattr(x, 'shape', None)}, "
                    f"y_unique={torch.unique(y)}")

            x_s, y_s = self._run_via_subprocess(x, y, per_class, device)

        if bool(self.cfg.get("debug", False)):
            if torch.is_tensor(y_s) and y_s.dim() == 1 and y_s.dtype in (torch.int64, torch.int32, torch.int16):
                counts = [(int(c), int((y_s == c).sum())) for c in torch.unique(y_s)]
            else:
                counts = "soft" if torch.is_tensor(y_s) and y_s.dim() == 2 else "unknown"
            print("[RDED-ADAPTER] out: x_s.shape={}, per-class counts={}".format(getattr(x_s, "shape", None), counts))

        x_out = x_s.detach().cpu().contiguous()
        y_out = y_s.detach().cpu().contiguous()
        if torch.is_tensor(y_out) and y_out.dim() == 2 and not y_out.dtype.is_floating_point:
            y_out = y_out.float()
        return TensorDataset(x_out, y_out)
    
    # load entire dataset into memory efficiently
    def _gather(self, dataset, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    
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
                pin_memory=(device.type == "cuda"),
            )

        gather_limit = self.cfg.get("gather_limit", None)
        seen = 0

        xs, ys = [], []
        for batch in loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                xb = batch[0]
                yb = batch[1]
                # Prefer unnormalized/not-augmented view when available (e.g., MyCIFAR100 returns it at idx 2)
                if len(batch) >= 3 and torch.is_tensor(batch[2]) and torch.is_tensor(xb):
                    if batch[2].shape == xb.shape:
                        xb = batch[2]
            else:
                raise ValueError("Expected batches like (images, labels).")

            xb = xb.to(device, non_blocking=True)
            if xb.dtype not in (torch.float16, torch.float32, torch.float64):
                xb = xb.float()
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)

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
        Debug/ablation path: skip any RDED backend and just subsample real images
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
    

    #
    def _run_via_subprocess(self, x:torch.Tensor, y:torch.Tensor, per_class: int,
                            device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rded_root is None:
            raise RuntimeError("no rded backend and no root provided, subprocess")
        main_py = (self.rded_root / self.main_py_rel).resolve()
        if not main_py.exists():
            raise FileNotFoundError(f"main.py not found at {main_py}, subprocess")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # save input to cpu .pt files 
            in_x = td / "in_x.pt"
            in_y = td / "in_y.pt"
            out_x = td / "out_x.pt"
            out_y = td / "out_y.pt"

            torch.save(x.detach().cpu(), in_x.as_posix())
            torch.save(y.detach().cpu(), in_y.as_posix())

            cfg_min = {
                "iters": int(self.cfg.get("iters", 500)),
                "lr": float(self.cfg.get("lr", 0.1)),
                "augment": bool(self.cfg.get("augment", True)),
                "seed": int(self.cfg.get("seed", 1)),
                "device": str(device),
            }
            if "dataset_name" in self.cfg:
                cfg_min["dataset_name"] = self.cfg.get("dataset_name")
            
            for opt_key in (
                "teacher_ckpt",
                "factor",
                "num_crop",
                "mipc",
                "full",
                "debug",
                "select_strategy",
                "purity_filter",
                "use_soft_labels",
                "kd_temp",
                "selector_bs",
                "arch_name",
            ):
                if opt_key in self.cfg:
                    cfg_min[opt_key] = self.cfg[opt_key]


            cfg_json = (td / "cfg.json")
            cfg_json.write_text(json.dumps(cfg_min))
            print(f"[RDED-ADAPTER] subprocess cfg_json={cfg_json} cfg_keys={sorted(cfg_min.keys())}")

            # commands
            cmd = [
                sys.executable,
                str(main_py),
                "--inputs", str(in_x),
                "--labels", str(in_y),
                "--per-class", str(int(per_class)),
                "--cfg-json", str(cfg_json),
                "--out-x", str(out_x),
                "--out-y", str(out_y),
                "--rded-root", str(self.rded_root),
            ]
            print(f"[RDED-ADAPTER] subprocess cmd={' '.join(cmd)}")

            env = os.environ.copy()
            env["RDED_ROOT"] = str(self.rded_root)
            py_paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            py_paths.insert(0, str(self.rded_root))
            if (self.rded_root / "RDED").exists():
                py_paths.insert(0, str(self.rded_root / "RDED"))
            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_paths))

            proc = subprocess.run(
                cmd,
                cwd=str(self.rded_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                env=env, 
            )
            if proc.returncode != 0:
                raise RuntimeError(f"RDED subprocess failed ({proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            x_s = torch.load(out_x.as_posix(), map_location=device)
            y_s = torch.load(out_y.as_posix(), map_location=device)
            if not isinstance(x_s, torch.Tensor) or not isinstance(y_s, torch.Tensor):
                raise TypeError("main.py did not produce tensors.")
            if x_s.dim() != 4 or y_s.dim() != 1 or x_s.shape[0] != y_s.shape[0]:
                raise ValueError("main.py must save [M,C,H,W] and [M].")
            return x_s, y_s

    
    def _run_rded(self, x: torch.Tensor, y: torch.Tensor, per_class: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.backend is None:
            raise RuntimeError("rded backend not found, _run_rded")
        # call backend
        #x_s, y_s = self.backend(x, y, per_class, self.cfg, device)
        out = self.backend(x, y, per_class, self.cfg, device)
        if isinstance(out, tuple) and len(out) == 3:
            x_s, y_s, y_hard = out
        else:
            x_s, y_s = out
            y_hard = None
        # check output
        if not isinstance(x_s, torch.Tensor) or not isinstance(y_s, torch.Tensor):
            raise TypeError("RDED backend not return (Tensor, Tensor), _run_rded")
        if x_s.dim() != 4 or y_s.dim() != 1 or x_s.shape[0] != y_s.shape[0]:
            raise ValueError("backend not returning shape[m,c,h,w] and [m], _run_rded")
        return x_s, y_s, y_hard

    
    def _resolve_backend(self) -> Optional[Callable]:
        if self.rded_root is not None:
            r = self.rded_root.as_posix()
            if r not in sys.path:
                sys.path.insert(0, r)

        candidates = [
            ("RDED.synthesize.api", "distill_dataset"),
            ("synthesize.api", "distill_dataset"),
            ("scripts.api", "distill_dataset"),
            ("api", "distill_dataset"),
            ("runner", "distill"),
            ("main", "distill"),
        ]

        for path, name in candidates:
            try:
                old_argv = sys.argv
                sys.argv = [old_argv[0]]

                if self.cfg.get("debug", False):
                    print(f"[RDEDDistiller] Trying backend {path}.{name}")
                mod = importlib.import_module(path)
            except Exception as e:
                if self.cfg.get("debug", False):
                    print(f"[RDEDDistiller] Failed importing {path}: {e}")
                sys.argv = old_argv
                continue
            finally:
                sys.argv = old_argv

            fn = getattr(mod, name, None)
            if callable(fn):
                if self.cfg.get("debug", False):
                    try:
                        import inspect
                        file_path = inspect.getsourcefile(fn) or "unknown"
                    except Exception:
                        file_path = "unknown"
                    print(f"[RDEDDistiller] USING backend {path}.{name} file={file_path}")
                return self._wrap_backend(fn)
            else:
                if self.cfg.get("debug", False):
                    print(f"[RDEDDistiller] {path}.{name} is not callable")

        if self.cfg.get("debug", False):
            print("[RDEDDistiller] No Python backend found, will fall back to subprocess bridge.")
        return None


        
    def _wrap_backend(self, fn: Callable) -> Callable:
        def call(x, y, per_class, cfg, device):
            print("[RDED-ADAPTER] grad_enabled_at_backend_entry =", torch.is_grad_enabled())
            extra = {}
            for k in (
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
    
        
