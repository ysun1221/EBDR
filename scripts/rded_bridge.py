#RDED_CL/scripts/rded_bridge
import argparse
import json
import random
from pathlib import Path
import sys
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description="RDED bridge CLI (standalone stub)")
    p.add_argument("--inputs", required=True, help="Path to input tensor .pt (float BCHW)")
    p.add_argument("--labels", required=True, help="Path to labels tensor .pt (long [N])")
    p.add_argument("--per-class", type=int, required=True, help="Target samples per class")
    p.add_argument("--cfg-json", required=True, help="Path to minimal RDED cfg JSON")
    p.add_argument("--out-x", required=True, help="Path to save distilled images tensor")
    p.add_argument("--out-y", required=True, help="Path to save distilled labels tensor")
    p.add_argument("--rded-root", default="", help="Path to upstream RDED repo root (optional)")
    return p.parse_args()


def main():
    args = parse_args()

    rded_root = Path(args.rded_root).resolve() if args.rded_root else Path(__file__).resolve().parent.parent
    for extra in (rded_root, rded_root / "RDED"):
        if extra.exists():
            ep = extra.as_posix()
            if ep not in sys.path:
                sys.path.insert(0, ep)

    x = torch.load(args.inputs, map_location="cpu")
    y = torch.load(args.labels, map_location="cpu")

    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("inputs/labels must be saved torch.Tensors")
    if x.dim() != 4 or y.dim() != 1 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Bad shapes: x={tuple(x.shape)} y={tuple(y.shape)} (need [N,C,H,W] and [N])")

    cfg_path = Path(args.cfg_json)
    cfg = json.loads(cfg_path.read_text())
    seed = int(cfg.get("seed", 1))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # Some upstream modules parse sys.argv on import; sanitize argv to avoid
    # our caller's CLI flags being mis-read.
    old_argv = sys.argv
    sys.argv = [old_argv[0]]
    try:
        try:
            from RDED.synthesize.api import distill_dataset
            import inspect
            print(inspect.signature(distill_dataset))
        except Exception:
            from synthesize.api import distill_dataset  # fallback if RDED is already on PYTHONPATH
    finally:
        sys.argv = old_argv

    extra_kwargs = {}
    for key in ("iters", "lr", "augment", "seed", "teacher_ckpt", "teacher_arch", "full", "num_crop", "factor", "mipc", "debug", "use_soft_labels", "soft_labels", "kd_temp", "selector_bs", "select_strategy","purity_filter"):
        if key in cfg:
            extra_kwargs[key] = cfg[key]

    # Some downstream imports (e.g., RDED/argument.py) also parse sys.argv
    # when distill_dataset executes. Keep argv clean for the duration.
    old_argv = sys.argv
    sys.argv = [old_argv[0]]
    try:
        x_s, y_s = distill_dataset(
            x,
            y,
            per_class=int(args.per_class),
            device=str(device),
            **extra_kwargs,
        )
    finally:
        sys.argv = old_argv

    torch.save(x_s, args.out_x)
    torch.save(y_s, args.out_y)


if __name__ == "__main__":
    main()
