"""Atomic, compatibility-checked checkpoint serialization and RNG state management."""

from __future__ import annotations

import os
import platform
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_states(dataloader_generator: torch.Generator | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and DataLoader RNG states without unsafe pickle."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    states: dict[str, Any] = {
        "python": [int(py_state[0]), list(py_state[1]), py_state[2]],
        "numpy": {
            "bit_generator": str(np_state[0]),
            "key": np_state[1].tolist(),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator": (
            dataloader_generator.get_state() if dataloader_generator is not None else None
        ),
    }
    return states


def restore_rng_states(
    states: dict[str, Any],
    dataloader_generator: torch.Generator | None = None,
) -> None:
    """Restore Python, NumPy, PyTorch CPU/CUDA, and DataLoader RNG states."""
    py_raw = states["python"]
    random.setstate((int(py_raw[0]), tuple(py_raw[1]), py_raw[2]))

    np_raw = states["numpy"]
    np.random.set_state(
        (
            str(np_raw["bit_generator"]),
            np.asarray(np_raw["key"], dtype=np.uint32),
            int(np_raw["pos"]),
            int(np_raw["has_gauss"]),
            float(np_raw["cached_gaussian"]),
        )
    )

    torch_cpu = states["torch_cpu"]
    if isinstance(torch_cpu, torch.Tensor):
        torch.set_rng_state(torch_cpu.cpu())

    torch_cuda = states.get("torch_cuda")
    if torch_cuda is not None and torch.cuda.is_available():
        cuda_tensors = [t.cpu() if isinstance(t, torch.Tensor) else t for t in torch_cuda]
        if len(cuda_tensors) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_tensors)

    dl_state = states.get("dataloader_generator")
    if dataloader_generator is not None and isinstance(dl_state, torch.Tensor):
        dataloader_generator.set_state(dl_state.cpu())


def atomic_torch_save(payload: dict[str, Any], target_path: str | Path) -> Path:
    """Save checkpoint safely using a temporary file and atomic os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=f".{dest.stem}_", suffix=".tmp", delete=False
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_software_metadata() -> dict[str, str]:
    """Capture software runtime versions as plain Python strings for checkpoint provenance."""
    return {
        "python_version": str.__str__(platform.python_version()),
        "torch_version": str.__str__(torch.__version__),
        "cuda_build": str(torch.version.cuda),
        "platform": str.__str__(platform.platform()),
    }


def load_verified_checkpoint(
    checkpoint_path: str | Path,
    expected_architecture: str | None = None,
    expected_version: str | None = None,
    expected_feature_names: list[str] | tuple[str, ...] | None = None,
    expected_preprocessing_fingerprint: str | None = None,
    expected_validation_fingerprint: str | None = None,
    expected_seed: int | None = None,
) -> dict[str, Any]:
    """Safely load a local checkpoint with weights_only=True and validate compatibility."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if ckpt.stat().st_size == 0:
        raise ValueError(f"Checkpoint file is empty/corrupted: {ckpt}")

    try:
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to safely load checkpoint {ckpt}: {exc}") from exc

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint {ckpt} is missing 'model_state_dict'.")

    arch_cfg = payload.get("architecture_config", {})
    if expected_architecture is not None and arch_cfg.get("architecture") != expected_architecture:
        raise ValueError(
            f"Architecture mismatch: expected {expected_architecture!r}, "
            f"got {arch_cfg.get('architecture')!r}."
        )
    if expected_version is not None and payload.get("version") != expected_version.upper():
        raise ValueError(
            f"Version mismatch: expected {expected_version!r}, got {payload.get('version')!r}."
        )
    if expected_feature_names is not None and list(payload.get("feature_names", [])) != list(
        expected_feature_names
    ):
        raise ValueError(
            f"Feature schema mismatch: expected {list(expected_feature_names)}, "
            f"got {payload.get('feature_names')}."
        )
    if (
        expected_preprocessing_fingerprint is not None
        and payload.get("preprocessing_fingerprint") != expected_preprocessing_fingerprint
    ):
        raise ValueError("Preprocessing fingerprint mismatch in checkpoint.")
    if (
        expected_validation_fingerprint is not None
        and payload.get("validation_protocol_fingerprint") != expected_validation_fingerprint
    ):
        raise ValueError("Validation protocol fingerprint mismatch in checkpoint.")
    if expected_seed is not None and int(payload.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"Seed mismatch: expected {expected_seed}, got {payload.get('seed')}.")

    return payload
