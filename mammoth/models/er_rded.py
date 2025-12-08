# mammoth/models/er_rded.py
from __future__ import annotations
import os
import sys
from typing import Any, Dict, Optional, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset, ConcatDataset

from .er import Er
from utils.buffer import Buffer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cl_utils.rded_adapter import RDEDDistiller
# customized mammoth model, wires experience replay model with rded
# at task bounds

@staticmethod
def _infer_task_labels(ds, cap=5000):
    """Infer which labels are present in dataset for the current task,
        Collect a set of labels present in this task."""
    labels = set()
    n = len(ds) if hasattr(ds, "__len__") else cap
    n = min(n, cap)
    for i in range(n):
        try:
            item = ds[i]
            labels.add(_extract_label(item))
        except StopIteration:
            break
        except Exception:
            continue
    if not labels:
        for attr in ("classes", "targets", "labels"):
            if hasattr(ds, attr):
                seq = getattr(ds, attr)
                try:
                    return set(int(v) for v in list(seq))
                except Exception:
                    pass
    return labels

# extend er model
class ErRDED(Er):
    NAME = "er_rded"

    @staticmethod
    def _extract_label(item):
        """Return int label from a dataset item that can be tuple/list/dict."""
        import torch
        if isinstance(item, (tuple, list)):
            if len(item) >= 2:
                y = item[1]
            else:
                raise ValueError("Tuple/List item has <2 elements.")
        elif isinstance(item, dict):
            for k in ("target", "label", "y"):
                if k in item:
                    y = item[k]
                    break
            else:
                raise ValueError("Dict item missing target/label/y.")
        else:
            raise ValueError(f"Unsupported item type: {type(item)}")

        if isinstance(y, torch.Tensor):
            y = int(y.item())
        else:
            y = int(y)
        return y

    @staticmethod
    def get_parser(parser):
        """reuse ER argument and add rded argument"""
        parser = Er.get_parser(parser)

        g = parser.add_argument_group("RDED")
        g.add_argument(
            "--rded_gather_limit",
            type=int,
            default=None,
            help="Max number of real images RDED will load per distill call (for memory control).",
        )
        g.add_argument("--rded_root", type=str, required=True,
                       help="Absolute path to RDED_CL (project root) or RDED repo root.")
        g.add_argument("--rded_bridge_rel", type=str, default="scripts/rded_bridge.py",
                       help="Path to bridge script (relative to --rded_root).")
        g.add_argument("--rded_per_class", type=int, default=10,
                       help="Synthetic images per class produced *per task* before merging.")
        g.add_argument("--rded_iters", type=int, default=500)
        g.add_argument("--rded_lr", type=float, default=0.1)
        g.add_argument("--rded_augment", type=int, default=1)
        g.add_argument("--rded_seed", type=int, default=1)
        g.add_argument("--rded_gather_bs", type=int, default=256,
                       help="Batch size used by adapter to gather raw dataset into RAM.")
        g.add_argument("--rded_gather_workers", type=int, default=0,
                       help="Windows-safe: keep 0 on Windows; >0 ok on Linux.")
        #new
        g.add_argument(
            "--teacher_ckpt",
            type=str,
            required=True,
            help="Path to the offline-trained teacher .pth checkpoint."
        )
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        """parameter:
            backbone: the neural network model
            loss: loss function
            args: parsed cli arguments
            transform: data augmentation/preprocess transform
            dataset: dataset
        """
        super().__init__(backbone, loss, args, transform, dataset=dataset)

        assert isinstance(self.buffer, Buffer), "ER should provide a Buffer instance."

        self._buf_limit: int = int(self.args.buffer_size)

        # new
        teacher_ckpt = getattr(args, "teacher_ckpt", None)
        if teacher_ckpt is None:
            raise ValueError(
                "ErRDED requires --teacher_ckpt pointing to the offline-trained teacher checkpoint."
            )

        self._rded_cfg: Dict[str, Any] = dict(
            iters=int(args.rded_iters),
            lr=float(args.rded_lr),
            augment=bool(args.rded_augment),
            seed=int(args.rded_seed),
            gather_bs=int(args.rded_gather_bs),
            gather_workers=int(args.rded_gather_workers),
            teacher_ckpt=getattr(args, "teacher_ckpt", None),
        )
        if getattr(args, "rded_gather_limit", None) is not None:
            self._rded_cfg["gather_limit"] = int(args.rded_gather_limit)
        self._rded = RDEDDistiller(
            cfg=self._rded_cfg,
            rded_root=args.rded_root,
            main_py_rel=args.rded_bridge_rel,
            backend=None,
        )
        self._rded_per_class: int = int(args.rded_per_class)

        self._bank_x: Optional[torch.Tensor] = None
        self._bank_y: Optional[torch.Tensor] = None

        self._current_task_pos: int = 0
        #new
        self._replay_loader = None
        self._replay_iter = None


    def _extract_indexable_train_ds(self, dataset) -> Dataset:
        """extract an indexable train dataset from the dataset object that mammoth passes into endtask"""
        if hasattr(dataset, "train_loader") and dataset.train_loader is not None:
            tl = dataset.train_loader
            if isinstance(tl, (list, tuple)):
                task_idx = getattr(self, "current_task", 0)
                task_idx = max(0, min(task_idx, len(tl) - 1))
                tl = tl[task_idx]
            cand = getattr(tl, "dataset", None)
            if cand is not None and hasattr(cand, "__len__"):
                return cand

        cand = getattr(dataset, "train_dataset", None)
        if cand is not None:
            base = getattr(cand, "dataset", cand)
            if hasattr(base, "__len__"):
                return base

        raise RuntimeError(
            "ErRDED: could not extract an indexable train dataset for the completed task. "
            "update _extract_indexable_train_ds to match dataset structure."
        )

    def _update_buffer_from_bank(self, device):
        """
        Copy all distilled samples in self._bank_x/_bank_y into the replay buffer.

        - No random replacement: we always clear the buffer first.
        - If total distilled samples > buffer_size, keep the first max_n
          (older distilled samples have priority).
        """
        if self._bank_x is None or self._bank_y is None or self._bank_x.numel() == 0:
            if hasattr(self.buffer, "empty") and callable(self.buffer.empty):
                self.buffer.empty()
            return

        X = self._bank_x.to(device)
        Y = self._bank_y.to(device)

        max_n = int(self.args.buffer_size)
        if X.shape[0] > max_n:
            X = X[:max_n]
            Y = Y[:max_n]

        if hasattr(self.buffer, "empty") and callable(self.buffer.empty):
            self.buffer.empty()
        self.buffer.add_data(examples=X, labels=Y)



    def _rebalance_to_budget(
        self,
        bank_x: torch.Tensor,
        bank_y: torch.Tensor,
        device: torch.device,
        seed_offset: int = 0,
    ) -> torch.Tuple[torch.Tensor, torch.Tensor]:
        """rebalance a big bank of samples (bank_x , bank_y) to fit the replay buffer
            budget while preserving a roughly uniform perclass allocation"""
        classes: List[int] = torch.unique(bank_y).tolist()
        m_per = max(self._buf_limit // max(len(classes), 1), 1)

        g = torch.Generator(device=device).manual_seed(int(self.args.seed) + int(seed_offset))

        keep_x, keep_y = [], []
        for c in classes:
            idx = (bank_y == c).nonzero(as_tuple=True)[0]
            if idx.numel() <= m_per:
                take = idx
            else:
                perm = torch.randperm(idx.numel(), generator=g, device=device)
                take = idx[perm[:m_per]]
            keep_x.append(bank_x[take])
            keep_y.append(bank_y[take])

        new_x = torch.cat(keep_x, dim=0) if keep_x else bank_x.new_zeros((0, *bank_x.shape[1:]))
        new_y = torch.cat(keep_y, dim=0) if keep_y else bank_y.new_zeros((0,), dtype=bank_y.dtype)

        if new_x.shape[0] > self._buf_limit:
            perm = torch.randperm(new_x.shape[0], generator=g, device=device)[: self._buf_limit]
            new_x, new_y = new_x[perm], new_y[perm]

        return new_x, new_y

    def _seen_classes(self, dataset, device):
        """Return list of class ids present in the just-seen task dataset."""
        loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
        ys = []

        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) >= 2:
                        y = batch[1]
                    else:
                        item = batch[0]
                        if isinstance(item, dict):
                            y = item.get("targets") or item.get("labels") or item.get("y")
                        else:
                            continue
                elif isinstance(batch, dict):
                    y = batch.get("targets") or batch.get("labels") or batch.get("y")
                else:
                    continue

                if y is None:
                    continue

                if not torch.is_tensor(y):
                    try:
                        y = torch.as_tensor(y)
                    except Exception:
                        continue

                ys.append(y.to(device))

                if sum(t.numel() for t in ys) >= 50000:
                    break

        if not ys:
            return []

        y_all = torch.cat(ys)
        return sorted(torch.unique(y_all).tolist())

    def _merge_into_buffer(self, new_x, new_y, device):
        """Deterministically cap per-class count from RDED output."""
        max_n = int(self.args.buffer_size)

        classes = torch.unique(new_y).tolist()
        m_per = max(1, max_n // max(1, len(classes)))

        keep_x, keep_y = [], []
        for c in classes:
            idx = (new_y == c).nonzero(as_tuple=True)[0]
            take = idx[:m_per]
            keep_x.append(new_x[take])
            keep_y.append(new_y[take])

        X = torch.cat(keep_x, dim=0)
        Y = torch.cat(keep_y, dim=0)

        if X.shape[0] > max_n:
            X = X[:max_n]
            Y = Y[:max_n]

        self.buffer.empty()
        self.buffer.add_data(examples=X, labels=Y)


    class _XYDataset(Dataset):
        """Wrap any dataset so that __getitem__ returns only (x, y)."""
        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            item = self.base[idx]

            # tuple/list: (x, y) or (x, y, ...)
            if isinstance(item, (tuple, list)):
                if len(item) >= 2:
                    return item[0], item[1]
                raise ValueError("Base dataset item has <2 elements")

            # dict-style: look for common keys
            if isinstance(item, dict):
                x = item.get("input") or item.get("data") or item.get("x")
                y = item.get("target") or item.get("label") or item.get("y") or item.get("targets") or item.get("labels")
                if x is None or y is None:
                    raise ValueError("Dict item missing x/y keys")
                return x, y

            raise TypeError(f"Unsupported item type in _XYDataset: {type(item)}")

    def _buffer_as_dataset(self) -> Optional[TensorDataset]:
        """Convert current replay buffer to a TensorDataset or None if empty."""
        ex = getattr(self.buffer, "examples", None)
        lab = getattr(self.buffer, "labels", None)
        if ex is None or lab is None:
            return None
        if not (torch.is_tensor(ex) and torch.is_tensor(lab)):
            return None
        if ex.numel() == 0 or lab.numel() == 0:
            return None
        return TensorDataset(ex.detach().cpu().contiguous(),
                             lab.detach().cpu().contiguous())


    def _rebalance_bank_to_buffer(self, device):
        """
        Fill the replay buffer with distilled prototypes.

        - If total distilled samples <= buffer_size: keep EVERYTHING.
        - If total distilled samples > buffer_size: fall back to a
          class-balanced truncation.
        """

        if self._bank_x is None or self._bank_y is None or self._bank_x.numel() == 0:
            self.buffer.examples = None
            self.buffer.labels = None
            if hasattr(self.buffer, "num_seen_examples"):
                self.buffer.num_seen_examples = 0
            return

        bank_x = self._bank_x.to(device)
        bank_y = self._bank_y.to(device)

        max_n = int(self.args.buffer_size)

        if bank_x.shape[0] <= max_n:
            X = bank_x
            Y = bank_y
        else:
            classes = sorted(torch.unique(bank_y).tolist())
            max_per_class = max_n // max(1, len(classes))

            keep_x, keep_y = [], []
            for c in classes:
                idx = (bank_y == c).nonzero(as_tuple=True)[0]
                if idx.numel() > max_per_class:
                    idx = idx[:max_per_class]
                keep_x.append(bank_x[idx])
                keep_y.append(bank_y[idx])

            X = torch.cat(keep_x, dim=0) if keep_x else bank_x.new_zeros((0, *bank_x.shape[1:]))
            Y = torch.cat(keep_y, dim=0) if keep_y else bank_y.new_zeros((0,), dtype=bank_y.dtype)

            if X.shape[0] > max_n:
                X = X[:max_n]
                Y = Y[:max_n]

        self.buffer.examples = X.detach()
        self.buffer.labels = Y.detach()
        if hasattr(self.buffer, "num_seen_examples"):
            self.buffer.num_seen_examples = int(Y.shape[0])


    def begin_task(self, dataset) -> None:
        """
        Experiment A:
        - Do NOT distill at the beginning.
        - Train on the real dataset for this task (baseline ER behavior).
        - Replay buffer already contains distilled samples from previous tasks.
        """
        print(f"[ErRDED] begin_task {getattr(self, 'current_task', '?')}: "
              f"training on REAL data; replay buffer holds distilled data from past tasks.")

        buf_ds = self._buffer_as_dataset()
        if buf_ds is not None:
            self._replay_loader = DataLoader(
                buf_ds,
                batch_size=int(self.args.minibatch_size),
                shuffle=False,
                num_workers=0,
                pin_memory=False,
            )
            self._replay_iter = iter(self._replay_loader)
            print(f"[ErRDED] Replay loader built with {len(buf_ds)} samples.")
        else:
            self._replay_loader = None
            self._replay_iter = None
            print("[ErRDED] Replay loader is None (empty buffer).")

        try:
            super().begin_task(dataset)
        except AttributeError:
            pass


    def end_task(self, dataset) -> None:
        """
        Experiment A:

          - After training on REAL data for this task,
            distill this task's train dataset with RDED.
          - Append the distilled samples to a global bank (self._bank_x/_bank_y).
          - Deterministically rebalance that bank into the replay buffer with a per-class cap.
        """
        device = next(self.net.parameters()).device

        try:
            raw_ds = self._extract_indexable_train_ds(dataset)
        except RuntimeError:
            raw_ds = getattr(dataset, "train_dataset", None)
            if raw_ds is None:
                tl = getattr(dataset, "train_loader", None)
                if isinstance(tl, (list, tuple)):
                    t_idx = getattr(self, "current_task", 0)
                    t_idx = max(0, min(t_idx, len(tl) - 1))
                    tl = tl[t_idx]
                if tl is not None and hasattr(tl, "dataset"):
                    raw_ds = tl.dataset
            if raw_ds is None:
                raw_ds = dataset

        seen = self._seen_classes(raw_ds, device)
        n_seen = max(1, len(seen))

        per_class_target = int(self._rded_per_class)

        print(
            f"[ErRDED] end_task {getattr(self, 'current_task', '?')}: "
            f"distilling real data with RDED | classes={sorted(seen)} | "
            f"per_class_target={per_class_target}"
        )

        synth_ds = self._rded.distill(
            raw_ds,
            per_class=per_class_target,
            device=str(device),
        )

        xs = torch.stack([synth_ds[i][0] for i in range(len(synth_ds))], dim=0)
        ys = torch.tensor(
            [int(synth_ds[i][1]) for i in range(len(synth_ds))],
            dtype=torch.long,
        )

        try:
            sample = raw_ds[0]
            if isinstance(sample, (tuple, list)) and len(sample) >= 1:
                sample_x = sample[0]
            else:
                sample_x = sample

            if isinstance(sample_x, torch.Tensor) and sample_x.dim() == 3:
                H, W = sample_x.shape[-2], sample_x.shape[-1]
                if xs.shape[-2] != H or xs.shape[-1] != W:
                    xs = F.interpolate(
                        xs, size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )
        except Exception as e:
            print(f"[ErRDED] WARNING: could not resize distilled images: {e}")

        xs_cpu = xs.detach().cpu().contiguous()
        ys_cpu = ys.detach().cpu().contiguous()

        if self._bank_x is None:
            self._bank_x = xs_cpu
            self._bank_y = ys_cpu
        else:
            self._bank_x = torch.cat([self._bank_x, xs_cpu], dim=0)
            self._bank_y = torch.cat([self._bank_y, ys_cpu], dim=0)

        self._rebalance_bank_to_buffer(device)

        self._replay_loader = None
        self._replay_iter = None


        lab = getattr(self.buffer, "labels", None)
        if isinstance(lab, torch.Tensor) and lab.numel() > 0:
            n_seen = getattr(self.buffer, "num_seen_examples", lab.shape[0])
            lab_active = lab[:n_seen]
            uniq = torch.unique(lab_active)
            counts = {int(c): int((lab_active == c).sum()) for c in uniq}
            print(
                f"[ErRDED] buffer size: {n_seen} | classes: {sorted(counts.items())}"
            )


        try:
            super().end_task(dataset)
        except AttributeError:
            pass

    def _next_replay_batch(self, device):
        """
        Return (replay_x, replay_y) from self._replay_loader, or (None, None)
        if buffer is empty. Loops over the loader cyclically.
        """
        if self._replay_loader is None:
            return None, None

        if self._replay_iter is None:
            self._replay_iter = iter(self._replay_loader)

        try:
            rx_cpu, ry_cpu = next(self._replay_iter)
        except StopIteration:
            self._replay_iter = iter(self._replay_loader)
            try:
                rx_cpu, ry_cpu = next(self._replay_iter)
            except StopIteration:
                return None, None

        rx = rx_cpu.to(device, non_blocking=True)
        ry = ry_cpu.to(device, non_blocking=True)
        return rx, ry


    def observe(self, inputs, labels, not_aug_inputs, task_id=None, epoch=None, **kwargs):
        self.opt.zero_grad()
        device = inputs.device

        out_cur = self.net(inputs)
        loss_cur = self.loss(out_cur, labels)

        replay_x = replay_y = None
        if self._replay_loader is not None:
            if self._replay_iter is None:
                self._replay_iter = iter(self._replay_loader)
            try:
                replay_x_cpu, replay_y_cpu = next(self._replay_iter)
            except StopIteration:
                self._replay_iter = iter(self._replay_loader)
                replay_x_cpu, replay_y_cpu = next(self._replay_iter)

            replay_x = replay_x_cpu.to(device, non_blocking=True)
            replay_y = replay_y_cpu.to(device, non_blocking=True)

        if replay_x is not None:
            out_rep = self.net(replay_x)
            loss_rep = self.loss(out_rep, replay_y)

            lambda_cur = 0.05
            loss = lambda_cur * loss_cur + loss_rep
        else:
            loss = loss_cur

        loss.backward()
        self.opt.step()
        return loss.item()

