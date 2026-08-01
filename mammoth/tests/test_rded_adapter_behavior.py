from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from cl_utils.rded_adapter import RDEDDistiller


def test_gather_prefers_raw_tensor_from_triplet_batch() -> None:
    augmented = torch.zeros(4, 3, 2, 2)
    labels = torch.tensor([0, 1, 0, 1])
    raw_images = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2)
    loader = DataLoader(TensorDataset(augmented, labels, raw_images), batch_size=2)

    distiller = RDEDDistiller({}, backend=lambda *_args: None)
    gathered_images, gathered_labels = distiller._gather(loader, torch.device("cpu"))

    assert torch.equal(gathered_images, raw_images)
    assert torch.equal(gathered_labels, labels)


def test_distill_returns_cpu_contiguous_tensor_dataset() -> None:
    source_images = torch.arange(32, dtype=torch.float32).reshape(4, 2, 2, 2)
    source_labels = torch.tensor([0, 0, 1, 1])

    def backend(images, labels, per_class, config, device):
        assert per_class == 1
        assert config["seed"] == 7
        assert device == torch.device("cpu")
        return images[::2].transpose(2, 3), labels[::2]

    distiller = RDEDDistiller({"seed": 7}, backend=backend)
    distilled = distiller.distill(
        TensorDataset(source_images, source_labels),
        per_class=1,
        device="cpu",
    )
    distilled_images, distilled_labels = distilled.tensors

    assert distilled_images.device.type == "cpu"
    assert distilled_labels.device.type == "cpu"
    assert distilled_images.is_contiguous()
    assert distilled_labels.is_contiguous()
    assert torch.equal(distilled_labels, torch.tensor([0, 1]))


def test_backend_receives_supported_rded_options() -> None:
    received = {}

    def distill_function(images, labels, **options):
        received.update(options)
        return images[:1], labels[:1]

    distiller = RDEDDistiller(
        {
            "seed": 11,
            "factor": 2,
            "interaction_lambda": 0.25,
        },
        backend=RDEDDistiller({})._wrap_backend(distill_function),
    )
    distiller.distill(
        TensorDataset(torch.ones(2, 3, 2, 2), torch.tensor([0, 0])),
        per_class=1,
        device="cpu",
    )

    assert received["per_class"] == 1
    assert received["seed"] == 11
    assert received["factor"] == 2
    assert received["interaction_lambda"] == 0.25
