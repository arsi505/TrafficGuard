"""Unidirectional LSTM architecture for TrafficGuard (Research specialization: Faraz)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from trafficguard.models.base import TrafficForecastModel


class TrafficLSTM(TrafficForecastModel):
    """Single-layer unidirectional LSTM followed by a compact MLP regression head.

    Tensor transformations:
        1. Input: (B, L, F)
        2. nn.LSTM(F -> hidden_size, batch_first=True) -> out (B, L, hidden_size)
        3. Final timestep representation: out[:, -1, :] -> (B, hidden_size)
        4. Linear(hidden_size -> dense_hidden_size) + ReLU -> (B, dense_hidden_size)
        5. Linear(dense_hidden_size -> output_size) -> (B, output_size)
    """

    architecture_id = "lstm"

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 24,
        hidden_size: int = 64,
        num_layers: int = 1,
        bidirectional: bool = False,
        dense_hidden_size: int = 32,
        output_size: int = 1,
    ) -> None:
        super().__init__(
            input_size=input_size,
            sequence_length=sequence_length,
            output_size=output_size,
        )
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError(f"hidden_size must be a positive integer; got {hidden_size!r}.")
        if num_layers != 1:
            raise ValueError(f"Primary TrafficLSTM requires num_layers=1; got {num_layers!r}.")
        if bidirectional:
            raise ValueError("Primary TrafficLSTM must be unidirectional (bidirectional=False).")
        if not isinstance(dense_hidden_size, int) or dense_hidden_size < 1:
            raise ValueError(
                f"dense_hidden_size must be a positive integer; got {dense_hidden_size!r}."
            )

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dense_hidden_size = dense_hidden_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            bias=True,
            dropout=0.0,
        )
        self.fc1 = nn.Linear(hidden_size, dense_hidden_size, bias=True)
        self.relu_fc = nn.ReLU()
        self.fc_out = nn.Linear(dense_hidden_size, output_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute standardized next-hour prediction (B, 1) from (B, L, F) history."""
        self.validate_input(x)
        seq_out, _ = self.lstm(x)
        last_hidden = seq_out[:, -1, :]
        h = self.relu_fc(self.fc1(last_hidden))
        return self.fc_out(h)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return serializable LSTM architecture hyperparameters."""
        return {
            "architecture": self.architecture_id,
            "input_size": self.input_size,
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dense_hidden_size": self.dense_hidden_size,
            "output_size": self.output_size,
        }
