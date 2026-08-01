from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_internal_synthesis_module_exposes_runtime_surface() -> None:
    synthesis = importlib.import_module("cl_utils.replay_synthesis")

    assert callable(synthesis.distill_dataset)
    assert callable(synthesis.load_model)
    assert synthesis.ShufflePatches is not None


def test_runtime_sources_do_not_reference_removed_rded_package() -> None:
    runtime_files = [
        REPOSITORY_ROOT / "cl_utils" / "rded_adapter.py",
        REPOSITORY_ROOT / "mammoth" / "models" / "er_rded.py",
        REPOSITORY_ROOT / "mammoth" / "models" / "slca.py",
        REPOSITORY_ROOT / "scripts" / "rded_bridge.py",
    ]

    for runtime_file in runtime_files:
        source = runtime_file.read_text()
        assert "RDED.synthesize" not in source
        assert "synthesize.api" not in source
        assert "synthesize.utils" not in source
        assert "validation.utils" not in source


def test_legacy_rded_directory_is_removed() -> None:
    assert not (REPOSITORY_ROOT / "RDED").exists()


def test_er_rded_imports_when_mammoth_is_the_working_directory() -> None:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", "from models.er_rded import ErRDED"],
        cwd=REPOSITORY_ROOT / "mammoth",
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_replay_module_does_not_import_timm_eagerly() -> None:
    script = """
import builtins
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'timm':
        raise ModuleNotFoundError('timm intentionally unavailable')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from cl_utils import replay_synthesis
assert replay_synthesis.distill_dataset is not None
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_legacy_efficientnet_name_uses_torchvision_factory(monkeypatch) -> None:
    from torch import nn

    from cl_utils import replay_synthesis

    sentinel_model = nn.Sequential(nn.Flatten(), nn.Linear(1, 1))
    monkeypatch.setitem(
        replay_synthesis.torchvision_models.__dict__,
        "efficientnet_b0",
        lambda weights=None: sentinel_model,
    )

    loaded_model = replay_synthesis.load_model(
        model_name="efficientNet-b0",
        dataset="imagenet-1k",
        pretrained=False,
    )

    assert loaded_model is sentinel_model
