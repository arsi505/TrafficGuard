"""Shared base class and input validation contract for TrafficGuard models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class TrafficForecastModel(nn.Module, ABC):
    """Abstract base class defining the shared (B, L, F) -> (B, 1) model interface."""

    architecture_id: str

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 24,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        if not isinstance(input_size, int) or input_size < 1:
            raise ValueError(f"input_size must be a positive integer; got {input_size!r}.")
        if not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError(
                f"sequence_length must be a positive integer; got {sequence_length!r}."
            )
        if not isinstance(output_size, int) or output_size < 1:
            raise ValueError(f"output_size must be a positive integer; got {output_size!r}.")

        self.input_size = input_size
        self.sequence_length = sequence_length
        self.output_size = output_size

    def validate_input(self, x: torch.Tensor) -> None:
        """Validate model-ready input tensor shape (B, L, F) and float32 dtype."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor input; got {type(x).__name__}.")
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input tensor (batch, sequence_length, features); got shape {tuple(x.shape)}."
            )
        if x.shape[0] < 1:
            raise ValueError(f"Batch size must be >= 1; got {x.shape[0]}.")
        if x.shape[1] != self.sequence_length:
            raise ValueError(f"Expected sequence_length={self.sequence_length}; got {x.shape[1]}.")
        if x.shape[2] != self.input_size:
            raise ValueError(f"Expected input_size={self.input_size}; got {x.shape[2]}.")
        if x.dtype != torch.float32:
            raise TypeError(f"Expected float32 input tensor; got {x.dtype}.")

    @abstractmethod
    def get_architecture_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture parameters for checkpoint reconstruction."""
