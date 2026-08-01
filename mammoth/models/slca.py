"""
Slow Learner with Classifier Alignment.

Note:
    SLCA USES A CUSTOM BACKBONE (see `feature_extractor_type` argument)

Arguments:
    --feature_extractor_type: the type of convnet to use. `vit-b-p16` is the default: ViT-B/16 pretrained on Imagenet 21k (**NO** finetuning on ImageNet 1k)
"""
from utils.protected_buffer import ProtectedBuffer
from cl_utils.rded_adapter import RDEDDistiller
import logging
from torch.utils.data import Dataset
import torch.nn.functional as F



from utils import binary_to_boolean_type
from utils.args import *
from models.utils.continual_model import ContinualModel

import torch
from utils.conf import get_device
from models.slca_utils.slca import SLCA_Model
import torch.nn as nn
from cl_utils.replay_synthesis import load_model as rded_load_model


class SLCA(ContinualModel):
    """Continual Learning via Slow Learner with Classifier Alignment."""
    NAME = 'slca'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il']

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        parser.add_argument('--use_rded_buffer', type=binary_to_boolean_type, default=0)
        parser.add_argument('--buffer_size', type=int, default=500)
        parser.add_argument('--replay_bs', type=int, default=64)
        parser.add_argument('--replay_w', type=float, default=1.0)


        parser.add_argument('--replay_use_kd', type=binary_to_boolean_type, default=1)
        parser.add_argument('--replay_kd_T', type=float, default=10.0)

        parser.add_argument('--rded_root', type=str, default='.')
        parser.add_argument('--rded_bridge_rel', type=str, default='scripts/rded_bridge.py')
        parser.add_argument('--rded_per_class', type=int, default=2)
        parser.add_argument('--rded_factor', type=int, default=1)
        parser.add_argument('--rded_num_crop', type=int, default=5)
        parser.add_argument('--rded_mipc', type=int, default=300)
        parser.add_argument('--rded_input_size', type=int, default=224)
        parser.add_argument('--rded_arch_name', type=str, default='vit_base_patch16_224')
        parser.add_argument('--rded_teacher_dataset', type=str, default='imagenet-r')
        parser.add_argument('--rded_teacher_arch', type=str, default='vit_base_patch16_224')




        parser.add_argument('--prefix', type=str, default='reproduce')
        parser.add_argument('--memory_size', type=int, default=0)
        parser.add_argument('--memory_per_class', type=int, default=0)
        parser.add_argument('--fixed_memory', type=binary_to_boolean_type, default=0)
        parser.add_argument(
            '--feature_extractor_type',
            type=str,
            default='vit-b-p16',
            help='the type of feature extractor to use. `vit-b-p16` is the default: '
            'ViT-B/16 pretrained on Imagenet 21k (**NO** finetuning on ImageNet 1k)')
        parser.add_argument('--ca_epochs', type=int, default=5, help='number of epochs for classifier alignment')
        parser.add_argument('--ca_with_logit_norm', type=float, default=0.1)
        parser.add_argument('--milestones', type=str, default='40')
        parser.add_argument('--lr_decay', type=float, default=0.1)
        parser.add_argument('--virtual_bs_n', '--virtual_bs_iterations', dest='virtual_bs_iterations',
                            type=int, default=1, help="virtual batch size iterations")
        return parser

    def _task_offsets_from_class(self, y: int):
        cpt = getattr(self.dataset, "N_CLASSES_PER_TASK", 20)
        if isinstance(cpt, list):
            import numpy as _np
            cs = _np.cumsum(cpt)
            t = int(_np.argmax(cs > y))
            o2 = int(cs[t])
            o1 = int(o2 - cpt[t])
            return o1, o2
        else:
            cpt = int(cpt)
            t = int(y // cpt)
            o1 = t * cpt
            o2 = o1 + cpt
            return o1, o2



    def __init__(self, backbone, loss, args, transform, dataset=None):
        self.device = get_device()
        del backbone
        logging.warning("-" * 20)
        logging.warning(f"SLCA USES A CUSTOM BACKBONE: {args.feature_extractor_type}")
        logging.warning("-" * 20)

        backbone = SLCA_Model(self.device, args)
        if isinstance(args.milestones, str):
            args.milestones = args.milestones.split(',')

        n_features = backbone._network.convnet.feature_dim

        super().__init__(backbone, loss, args, transform, dataset=dataset)

        self.class_means = torch.zeros(self.num_classes, n_features).to(self.device)
        self.class_covs = torch.zeros(self.num_classes, n_features, n_features).to(self.device)

        self.use_rded_buffer = bool(int(getattr(args, 'use_rded_buffer', 0)))
        self.buffer = None
        self.rded = None

        if self.use_rded_buffer:
            self.buffer = ProtectedBuffer(args.buffer_size, device=self.device)

            cfg = dict(
                factor=int(args.rded_factor),
                num_crop=int(args.rded_num_crop),
                mipc=int(args.rded_mipc),
                input_size=int(args.rded_input_size),
                seed=int(getattr(args, "seed", 0)),
                dataset_name=str(args.rded_teacher_dataset),
                teacher_arch=str(args.rded_teacher_arch),
                teacher_ckpt=getattr(args, "teacher_ckpt", None),
                debug=0,
                identity=0,
                gather_bs=256,
                gather_workers=0,
                iters=0,
                lr=0.0,
                augment=1,
            )
            self.rded = RDEDDistiller(cfg=cfg, rded_root=args.rded_root, main_py_rel=args.rded_bridge_rel, backend=None)

        self.replay_use_kd = bool(int(getattr(args, "replay_use_kd", 1)))
        self.replay_kd_T = float(getattr(args, "replay_kd_T", 10.0))
        self._kd_criterion = nn.KLDivLoss(reduction="batchmean")

        self._rded_teacher = None
        self._im_mean = None
        self._im_std = None

        if self.use_rded_buffer:
            nclass = int(getattr(self.dataset, "N_CLASSES", 200))
            self._rded_teacher = rded_load_model(
                model_name=str(args.rded_teacher_arch),
                dataset=str(args.rded_teacher_dataset),
                pretrained=True,
                classes=list(range(nclass)),
            ).to(self.device)
            self._rded_teacher.eval()
            for p in self._rded_teacher.parameters():
                p.requires_grad = False

            self._im_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1,3,1,1)
            self._im_std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1,3,1,1)





    def get_parameters(self):
        return self.net._network.parameters()

    def end_task(self, dataset):
        self.net._network.fc.backup()

        orig_tf = dataset.train_loader.dataset.transform

        if self.use_rded_buffer and self.rded is not None:
            class _XYFromLoader(Dataset):
                def __init__(self, loader):
                    xs, ys = [], []
                    for batch in loader:
                        x, y = batch[0], batch[1]
                        if len(batch) >= 3 and torch.is_tensor(batch[2]) and batch[2].shape == x.shape:
                            x = batch[2]
                        xs.append(x)
                        ys.append(y)
                    self.x = torch.cat(xs, dim=0)
                    self.y = torch.cat(ys, dim=0).long()

                def __len__(self): return self.y.shape[0]
                def __getitem__(self, i): return self.x[i], int(self.y[i].item())

            base_ds = _XYFromLoader(dataset.train_loader)
            x0, y0 = base_ds[0]
            print("[DBG RDED base_ds] shape", tuple(x0.shape), "min/max", float(x0.min()), float(x0.max()))


        dataset.train_loader.dataset.transform = self.dataset.TEST_TRANSFORM
        class_means, class_covs = self.net.my_compute_class_means(dataset.train_loader, self.offset_1, self.offset_2)

        dataset.train_loader.dataset.transform = orig_tf

        for k in class_means:
            self.class_means[k] = class_means[k]
            self.class_covs[k] = class_covs[k]

        if self.use_rded_buffer and self.rded is not None:
            class _Resize(Dataset):
                def __init__(self, base, out_size):
                    self.base = base
                    self.out = int(out_size)
                def __len__(self): return len(self.base)
                def __getitem__(self, i):
                    x, y = self.base[i]
                    if x.dim() == 3:
                        x = x.unsqueeze(0)
                    x = F.interpolate(x.float(), size=(self.out, self.out),
                                    mode="bilinear", align_corners=False).squeeze(0)
                    return x, y

            distill_ds = _Resize(base_ds, out_size=self.args.rded_input_size)

            syn_ds = self.rded.distill(distill_ds, per_class=int(self.args.rded_per_class), device=str(self.device))
            xs = torch.stack([syn_ds[i][0] for i in range(len(syn_ds))], dim=0)
            ys = torch.tensor([int(syn_ds[i][1]) for i in range(len(syn_ds))], dtype=torch.long)


            with torch.no_grad():
                x_dev = xs.to(self.device).float()
                y_dev = ys.to(self.device).long()

                # Evaluate on seen classes so far
                logits = self.net._network(x_dev, bcb_no_grad=True)['logits']
                logits_seen = logits[:, :self.offset_2]
                mask = (y_dev >= 0) & (y_dev < self.offset_2)

                if mask.any():
                    pred = logits_seen[mask].argmax(dim=1)
                    acc = (pred == y_dev[mask]).float().mean().item()
                    conf = torch.softmax(logits_seen[mask], dim=1).max(dim=1).values.mean().item()
                    print(f"[DBG DISTILLED CHECK] n={int(mask.sum())} acc={acc*100:.2f}% mean_maxP={conf:.3f}")

                # Compare to a small raw subset from base_ds (same task classes)
                # (grab up to 256 examples)
                raw_xs, raw_ys = [], []
                for i in range(min(len(base_ds), 256)):
                    rx, ry = base_ds[i]
                    raw_xs.append(rx)
                    raw_ys.append(ry)
                raw_x = torch.stack(raw_xs, dim=0).to(self.device).float()
                raw_y = torch.tensor(raw_ys, device=self.device).long()

                logits_r = self.net._network(raw_x, bcb_no_grad=True)['logits']
                logits_r = logits_r[:, :self.offset_2]
                mask_r = (raw_y >= 0) & (raw_y < self.offset_2)
                if mask_r.any():
                    pred_r = logits_r[mask_r].argmax(dim=1)
                    acc_r = (pred_r == raw_y[mask_r]).float().mean().item()
                    conf_r = torch.softmax(logits_r[mask_r], dim=1).max(dim=1).values.mean().item()
                    print(f"[DBG RAW CHECK] n={int(mask_r.sum())} acc={acc_r*100:.2f}% mean_maxP={conf_r:.3f}")



            xs = xs.to(self.buffer.device)
            ys = ys.to(self.buffer.device)

            cur_filled = getattr(self.buffer, "_protected_filled", 0)
            target = min(int(self.args.buffer_size), cur_filled + xs.shape[0])
            self.buffer.set_protected_size(target)
            self.buffer.add_data_protected(examples=xs, labels=ys)

        if self.current_task > 0:
            self.net._stage2_compact_classifier(self.class_means, self.class_covs, self.offset_1, self.offset_2)


    def begin_task(self, dataset):
        if self.current_task > 0:
            self.net._network.fc.recall()
        self.offset_1, self.offset_2 = self.dataset.get_offsets(self.current_task)
        self.net._cur_task += 1
        self.net._network.update_fc(self.offset_2 - self.offset_1)
        self.net._network.to(self.device)
        self.opt, self.custom_scheduler = self.net.get_optimizer()
        self.net._network.train()

        self.opt.zero_grad()

    def observe(self, inputs, labels, not_aug_inputs, epoch=0):
        if self.task_iteration == 0:
            print("[DBG]", "task", self.current_task, "offsets", self.offset_1, self.offset_2,
                "labels min/max", int(labels.min()), int(labels.max()))

        labels = labels.long()
        logits = self.net._network(inputs, bcb_no_grad=self.net.fix_bcb)['logits']
        loss = self.loss(logits[:, self.offset_1:self.offset_2], labels - self.offset_1)

        if (
            self.current_task > 0
            and self.use_rded_buffer
            and self.buffer is not None
            and (not self.buffer.is_empty())
            and self.replay_use_kd
            and getattr(self, "_rded_teacher", None) is not None
        ):
            bs = int(getattr(self.args, "replay_bs", 64))
            w0 = float(getattr(self.args, "replay_w", 0.05))
            w = w0 * min(1.0, self.current_task / 3.0)

            batch = self.buffer.get_data_protected(size=bs, transform=None, device=self.device)
            if batch is not None:
                rx, ry = batch[0].float(), batch[1].long()

                # teacher expects ImageNet normalization
                rx_t = (rx - self._im_mean) / self._im_std

                s_logits = self.net._network(rx, bcb_no_grad=True)['logits']
                with torch.no_grad():
                    t_logits = self._rded_teacher(rx_t)

                kd_total = 0.0
                count = 0
                T = float(self.replay_kd_T)

                for i in range(ry.numel()):
                    y = int(ry[i].item())
                    o1, o2 = self._task_offsets_from_class(y)
                    if y < o1 or y >= o2:
                        continue
                    t_slice = t_logits[i:i+1, o1:o2]
                    s_slice = s_logits[i:i+1, o1:o2]
                    soft_t = F.softmax(t_slice / T, dim=1)
                    log_s = F.log_softmax(s_slice / T, dim=1)
                    kd_total = kd_total + self._kd_criterion(log_s, soft_t) * (T * T)
                    count += 1

                if count > 0:
                    loss = loss + w * (kd_total / float(count))

        if self.task_iteration == 0:
            self.opt.zero_grad()

        torch.cuda.empty_cache()
        (loss / self.args.virtual_bs_iterations).backward()
        if self.task_iteration > 0 and self.task_iteration % self.args.virtual_bs_iterations == 0:
            self.opt.step()
            self.opt.zero_grad()

        return loss.item()


    def forward(self, x):
        logits = self.net._network(x)['logits']
        return logits[:, :self.offset_2]
