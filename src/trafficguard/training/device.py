"""Reliable CPU/CUDA device selection for TrafficGuard training and evaluation."""

from __future__ import annotations

import torch


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve device specification ('auto', 'cpu', 'cuda', 'cuda:0', ...) strictly.

    Explicit CUDA requests raise RuntimeError when CUDA is unavailable rather than
    silently switching the experiment's execution device.
    """
    if not isinstance(device_spec, str):
        raise TypeError(f"device_spec must be a string; got {type(device_spec).__name__}.")
    spec = device_spec.strip().lower()

    if spec == "cpu":
        return torch.device("cpu")

    if spec == "auto":
        if torch.cuda.is_available():
            try:
                probe = torch.zeros(1, device="cuda:0")
                _ = (probe + 1.0).item()
                return torch.device("cuda:0")
            except RuntimeError:
                return torch.device("cpu")
        return torch.device("cpu")

    if spec == "cuda" or spec.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Explicit device {device_spec!r} requested, but CUDA is unavailable."
            )
        if spec == "cuda":
            return torch.device("cuda:0")
        idx_str = spec.split(":", maxsplit=1)[1]
        if not idx_str.isdigit():
            raise ValueError(f"Invalid CUDA device specification: {device_spec!r}.")
        idx = int(idx_str)
        if idx >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {idx} out of range (available count={torch.cuda.device_count()})."
            )
        return torch.device(f"cuda:{idx}")

    raise ValueError(f"Unsupported device specification {device_spec!r}; use auto|cpu|cuda|cuda:0.")
