# Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
from torch.nn import functional as F
from utils.args import ArgumentParser, add_management_args, add_experiment_args

from models.utils.continual_model import ContinualModel
from utils.buffer import Buffer

def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description='LODE-ER (ported)')

    add_management_args(parser)
    add_experiment_args(parser)

    # Mammoth rehearsal flags (match your ER-ACE command)
    parser.add_argument('--buffer_size', type=int, required=True,
                        help='Replay buffer size.')
    parser.add_argument('--minibatch_size', type=int, required=True,
                        help='Replay batch size.')

    # LODE-specific arg
    parser.add_argument('--rho', type=float, required=True,
                        help='LODE penalty weight.')

    return parser

# 没用改进的loss
def logmeanexp_previous(x, classes1, classes2, dim=None):
    """Stable computation of log(mean(exp(x))"""
    if dim is None:
        x, dim = x.view(-1), 0
    x_max, _ = torch.max(x, dim)
    x_max = x_max.detach()
    old_pre = torch.logsumexp(x[:, classes1], dim=1)
    new_pre = torch.logsumexp(x[:, classes2], dim=1)
    pre = torch.stack([old_pre, new_pre], dim=-1)
    return pre


class LODEER(ContinualModel):
    NAME = 'lodeer'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super().__init__(backbone, loss, args, transform, dataset=dataset)

        self.buffer = Buffer(self.args.buffer_size, self.device)
        # Prefer dataset metadata if available (Mammoth passes `dataset` into the model)
        self.n_classes_per_task = getattr(dataset, "N_CLASSES_PER_TASK", None)
        if self.n_classes_per_task is None:
            self.n_classes_per_task = getattr(args, "classes_per_task", None)

        self.task = 0
        self.num_classes = getattr(args, "n_classes", None)


    def end_task(self, dataset):
        self.task += 1

    def _ensure_class_meta(self, outputs: torch.Tensor):
        # outputs shape: [B, C]
        if self.num_classes is None:
            self.num_classes = outputs.shape[1]

        if self.n_classes_per_task is None:
            # Mammoth often uses one of these names
            n_tasks = getattr(self.args, "n_tasks", getattr(self.args, "num_tasks", None))
            if n_tasks is not None:
                self.n_classes_per_task = self.num_classes // int(n_tasks)
            else:
                # fallback: CIFAR100-224 is typically 10 tasks
                self.n_classes_per_task = self.num_classes // 10


    def inter_cls(self, logits, y, classes1, classes2):
        inter_logits = logmeanexp_previous(logits, classes1, classes2, dim=-1)
        inter_y = torch.ones_like(y)
        return F.cross_entropy(inter_logits, inter_y, reduction='none')

    def intra_cls(self, logits, y, classes):
        mask = torch.zeros_like(logits)
        mask[:, classes] = 1
        logits1 = logits - (1 - mask) * 1e9
        # ipdb.set_trace()
        return F.cross_entropy(logits1, y, reduction='none')

    def observe(self, inputs, labels, not_aug_inputs):

        self.opt.zero_grad()
        outputs = self.net(inputs)
        self._ensure_class_meta(outputs)

        if not self.buffer.is_empty():
            if self.task > 0:
                old_classes = torch.arange(self.task * self.n_classes_per_task, device=outputs.device)
                new_classes = torch.arange(self.task * self.n_classes_per_task, self.num_classes, device=outputs.device)

                assert len(old_classes) + len(new_classes) == self.num_classes
                buf = self.buffer.get_data(self.args.minibatch_size, transform=self.transform)
                buf_inputs, buf_labels = buf[0], buf[1]
                buf_outputs = self.net(buf_inputs)

                # all_output = torch.cat([outputs, buf_outputs])
                # all_labels = torch.cat([labels, buf_labels])
                # old_output = all_output[all_labels < len(old_classes)]
                # old_labels = all_labels[all_labels < len(old_classes)]
                # new_output = all_output[all_labels >= len(old_classes)]
                # new_labels = all_labels[all_labels >= len(old_classes)]
                # new_inter_cls = self.inter_cls(new_output, new_labels, old_classes, new_classes)
                # new_intra_cls = self.intra_cls(new_output, new_labels, new_classes)
                # loss = 1./self.task*new_inter_cls.mean() + new_intra_cls.mean() + self.args.alpha * F.cross_entropy(old_output, old_labels)

                new_inter_cls = self.inter_cls(outputs, labels, old_classes, new_classes)
                new_intra_cls = self.intra_cls(outputs, labels, new_classes)
                loss = self.args.rho/self.task*new_inter_cls.mean() + new_intra_cls.mean() + F.cross_entropy(buf_outputs, buf_labels)
            else:
                buf = self.buffer.get_data(self.args.minibatch_size, transform=self.transform)
                buf_inputs, buf_labels = buf[0], buf[1]

                buf_outputs = self.net(buf_inputs)
                loss = self.loss(outputs, labels) + self.loss(buf_outputs, buf_labels)
            loss /= 2.
        else:
            loss = self.loss(outputs, labels)

        loss.backward()
        self.opt.step()

        self.buffer.add_data(examples=not_aug_inputs,
                             labels=labels,
                             logits=outputs.data, task_labels=torch.ones_like(labels)*self.task)

        return loss.item()
