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
    debug = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    old_argv = sys.argv
    sys.argv = [old_argv[0]]
    try:
        try:
            from RDED.synthesize.api import distill_dataset
            if debug:
                import inspect
                print("[RDED-bridge] distill_dataset signature:", inspect.signature(distill_dataset))
        except Exception:
            from synthesize.api import distill_dataset
            if debug:
                import inspect
                print("[RDED-bridge] distill_dataset signature:", inspect.signature(distill_dataset))
    finally:
        sys.argv = old_argv

    if debug:
        x_cpu = x.detach().cpu()
        y_cpu = y.detach().cpu()
        uniq, cnt = torch.unique(y_cpu, return_counts=True)
        print(
            "[RDED-bridge] inputs:",
            "x.shape=", tuple(x_cpu.shape),
            "x.dtype=", x_cpu.dtype,
            "x.min/max=", (float(x_cpu.min()), float(x_cpu.max())),
            "y.shape=", tuple(y_cpu.shape),
            "y.dtype=", y_cpu.dtype,
            "y.min/max=", (int(y_cpu.min()), int(y_cpu.max())),
            "n_classes=", len(uniq),
        )
        if len(uniq) > 0:
            head = list(zip(uniq.tolist(), cnt.tolist()))[:10]
            print("[RDED-bridge] class counts (first 10):", head)
        print("[RDED-bridge] per_class:", int(args.per_class))
        print("[RDED-bridge] cfg keys:", sorted(cfg.keys()))

    extra_kwargs = {}
    for key in (
        "raw_slots",
        "interaction_temp",
        "interaction_steps",
        "interaction_energy",
        "interaction_lambda",
        "interaction_pool_mult",
        "iters",
        "lr",
        "augment",
        "seed",
        "teacher_ckpt",
        "full",
        "num_crop",
        "factor",
        "mipc",
        "input_size",
        "debug",
        "use_soft_labels",
        "soft_labels",
        "kd_temp",
        "selector_bs",
        "select_strategy",
        "purity_filter",
        "dataset_name",
        "dataset",
        "subset",
        "nclass",
        "arch_name",
        "model_name",
        "teacher_arch",
    ):
        if key in cfg:
            extra_kwargs[key] = cfg[key]

    old_argv = sys.argv
    sys.argv = [old_argv[0]]
    try:
            result = distill_dataset(
                x,
                y,
                per_class=int(args.per_class),
                device=str(device),
                **extra_kwargs,
            )

            soft_s = None
            if isinstance(result, (tuple, list)) and len(result) == 3:
                x_s, y_s, soft_s = result
            else:
                x_s, y_s = result
    finally:
        sys.argv = old_argv

    if debug:
        xs_cpu = x_s.detach().cpu()
        ys_cpu = y_s.detach().cpu()
        uniq_s, cnt_s = torch.unique(ys_cpu, return_counts=True)
        print(
            "[RDED-bridge] outputs:",
            "x_s.shape=", tuple(xs_cpu.shape),
            "x_s.dtype=", xs_cpu.dtype,
            "x_s.min/max=", (float(xs_cpu.min()), float(xs_cpu.max())),
            "y_s.shape=", tuple(ys_cpu.shape),
            "y_s.dtype=", ys_cpu.dtype,
            "y_s.min/max=", (int(ys_cpu.min()), int(ys_cpu.max())),
            "n_classes=", len(uniq_s),
        )
        if len(uniq_s) > 0:
            head = list(zip(uniq_s.tolist(), cnt_s.tolist()))[:10]
            print("[RDED-bridge] out class counts (first 10):", head)

    torch.save(x_s, args.out_x)
    torch.save(y_s, args.out_y)

    soft_path = Path(str(args.out_x) + ".soft.pt")
    if soft_s is not None:
        torch.save(soft_s, soft_path)
    elif soft_path.exists():
        soft_path.unlink()


if __name__ == "__main__":
    main()
