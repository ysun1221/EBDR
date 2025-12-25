"""
ProtectedBuffer extends the default Buffer by reserving a prefix of slots that
won't be overwritten by reservoir-style updates. Useful to pin distilled samples.
"""
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .buffer import Buffer


class ProtectedBuffer(Buffer):
    """
    Buffer with a protected prefix. Indices in [0, protected_size) are never
    overwritten by standard add_data; they can only be filled via
    add_data_protected.
    """

    def __init__(self, buffer_size: int, device: str = "cpu", sample_selection_strategy: str = "reservoir", **kwargs):
        super().__init__(buffer_size, device=device, sample_selection_strategy=sample_selection_strategy, **kwargs)
        self.protected_size = 0
        self._protected_filled = 0

    def set_protected_size(self, n: int) -> None:
        """
        Set how many initial slots are protected from being overwritten.
        """
        n = int(max(0, n))
        n = min(n, self.buffer_size)
        self.protected_size = n
        self._protected_filled = min(self._protected_filled, self.protected_size)

    def add_data_protected(self, examples, labels=None, logits=None, task_labels=None,
                           attention_maps=None, true_labels=None, sample_selection_scores=None):
        """
        Fill the protected prefix first. Once filled, fall back to the standard add_data logic
        (which will skip protected slots).
        """
        if examples is None or examples.shape[0] == 0:
            return

        if not hasattr(self, 'examples'):
            self.init_tensors(examples, labels, logits, task_labels, true_labels)

        for i in range(examples.shape[0]):
            if self._protected_filled < self.protected_size:
                index = self._protected_filled
                self._protected_filled += 1
                self.num_seen_examples = max(self.num_seen_examples, index + 1)

                self.examples[index] = examples[i].to(self.device)
                if labels is not None:
                    self.labels[index] = labels[i].to(self.device)
                if logits is not None:
                    self.logits[index] = logits[i].to(self.device)
                if task_labels is not None:
                    self.task_labels[index] = task_labels[i].to(self.device)
                if attention_maps is not None:
                    self.attention_maps[index] = [at[i].byte().to(self.device) for at in attention_maps]
                if sample_selection_scores is not None:
                    self.sample_selection_fn.update(index, sample_selection_scores[i])
                if true_labels is not None:
                    self.true_labels[index] = true_labels[i].to(self.device)
            else:
                self.add_data(
                    examples=examples[i:i+1],
                    labels=None if labels is None else labels[i:i+1],
                    logits=None if logits is None else logits[i:i+1],
                    task_labels=None if task_labels is None else task_labels[i:i+1],
                    attention_maps=None,
                    true_labels=None if true_labels is None else true_labels[i:i+1],
                    sample_selection_scores=None if sample_selection_scores is None else sample_selection_scores[i:i+1],
                )

    def add_data(self, examples, labels=None, logits=None, task_labels=None, attention_maps=None, true_labels=None, sample_selection_scores=None):
        """
        Same as Buffer.add_data, but skips overwriting protected slots.
        """
        if not hasattr(self, 'examples'):
            self.init_tensors(examples, labels, logits, task_labels, true_labels)

        for i in range(examples.shape[0]):
            if self.sample_selection_strategy == 'abs' or self.sample_selection_strategy == 'labrs':
                index = self.sample_selection_fn(self.num_seen_examples, labels=self.labels)
            elif self.sample_selection_strategy == 'balancoir':
                index = self.sample_selection_fn(self.num_seen_examples, labels=self.labels, proposed_class=labels[i])
            else:
                index = self.sample_selection_fn(self.num_seen_examples)
            self.num_seen_examples += 1
            if index >= 0:
                # Skip protected slots
                if index < self.protected_size:
                    continue

                if self.sample_selection_strategy == 'unlimited' and self.num_seen_examples > self._buffer_size:
                    self._buffer_size *= 2
                    self.init_tensors(examples, labels, logits, task_labels, true_labels)
                if self.sample_selection_strategy == 'balancoir':
                    self.sample_selection_fn.update_unique_map(labels[i], self.labels[index] if index < self.num_seen_examples else None)

                self.examples[index] = examples[i].to(self.device)
                if labels is not None:
                    self.labels[index] = labels[i].to(self.device)
                if logits is not None:
                    self.logits[index] = logits[i].to(self.device)
                if task_labels is not None:
                    self.task_labels[index] = task_labels[i].to(self.device)
                if attention_maps is not None:
                    self.attention_maps[index] = [at[i].byte().to(self.device) for at in attention_maps]
                if sample_selection_scores is not None:
                    self.sample_selection_fn.update(index, sample_selection_scores[i])
                if true_labels is not None:
                    self.true_labels[index] = true_labels[i].to(self.device)
