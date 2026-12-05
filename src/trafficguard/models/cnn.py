"""1D-CNN architecture for TrafficGuard (Research specialization: Faria)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from trafficguard.models.base import TrafficForecastModel


class TrafficCNN(TrafficForecastModel):
    """Two-layer 1D-CNN followed by a flattened MLP regression head.

    Tensor transformations:
        1. Input: (B, L, F)
        2. Transpose to channel-first: (B, F, L)
        3. Conv1d(F -> c1, k, padding=k//2) + ReLU -> (B, c1, L_1)
        4. Conv1d(c1 -> c2, k, padding=k//2) + ReLU -> (B, c2, L_2)
        5. Flatten: (B, c2 * L_2)  [1536 for default L=24, c2=64, stride=1]
        6. Linear(c2 * L_2 -> dense_hidden_size) + ReLU -> (B, dense_hidden_size)
        7. Linear(dense_hidden_size -> output_size) -> (B, output_size)
    """

    architecture_id = "cnn"

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 24,
        channels: Sequence[int] = (32, 64),
        kernel_size: int = 3,
        stride: int = 1,
        dense_hidden_size: int = 32,
        output_size: int = 1,
    ) -> None:
        super().__init__(
            input_size=input_size,
            sequence_length=sequence_length,
            output_size=output_size,
        )
        if len(channels) != 2 or any(int(c) < 1 for c in channels):
            raise ValueError(f"CNN requires exactly 2 positive channel counts; got {channels!r}.")
        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                f"CNN kernel_size must be a positive odd integer; got {kernel_size!r}."
            )
        if not isinstance(stride, int) or stride < 1:
            raise ValueError(f"CNN stride must be a positive integer; got {stride!r}.")
        if not isinstance(dense_hidden_size, int) or dense_hidden_size < 1:
            raise ValueError(
                f"dense_hidden_size must be a positive integer; got {dense_hidden_size!r}."
            )

        c1, c2 = int(channels[0]), int(channels[1])
        padding = kernel_size // 2

        self.channels = (c1, c2)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dense_hidden_size = dense_hidden_size

        self.conv1 = nn.Conv1d(
            in_channels=input_size,
            out_channels=c1,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=1,
            bias=True,
        )
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(
            in_channels=c1,
            out_channels=c2,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=1,
            bias=True,
        )
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten(start_dim=1)

        l_after_conv1 = ((sequence_length + 2 * padding - kernel_size) // stride) + 1
        l_after_conv2 = ((l_after_conv1 + 2 * padding - kernel_size) // stride) + 1
        if l_after_conv2 < 1:
            raise ValueError(
                f"Sequence length {sequence_length} too short for stride={stride}, kernel={kernel_size}."
            )
        self.conv_output_length = l_after_conv2
        self.flattened_dim = c2 * l_after_conv2

        self.fc1 = nn.Linear(self.flattened_dim, dense_hidden_size, bias=True)
        self.relu_fc = nn.ReLU()
        self.fc_out = nn.Linear(dense_hidden_size, output_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute standardized next-hour prediction (B, 1) from (B, L, F) history."""
        self.validate_input(x)
        h = x.transpose(1, 2)
        h = self.relu1(self.conv1(h))
        h = self.relu2(self.conv2(h))
        h = self.flatten(h)
        h = self.relu_fc(self.fc1(h))
        return self.fc_out(h)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return serializable CNN architecture hyperparameters."""
        return {
            "architecture": self.architecture_id,
            "input_size": self.input_size,
            "sequence_length": self.sequence_length,
            "channels": list(self.channels),
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "dense_hidden_size": self.dense_hidden_size,
            "output_size": self.output_size,
        }
