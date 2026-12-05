"""Sequential hybrid CNN-LSTM architecture for TrafficGuard (Research specialization: Arslan)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from trafficguard.models.base import TrafficForecastModel


class TrafficCNNLSTM(TrafficForecastModel):
    """1D temporal convolution feature extractor followed by unidirectional LSTM and MLP head.

    Tensor transformations:
        1. Input: (B, L, F)
        2. Transpose to channel-first: (B, F, L)
        3. Conv1d(F -> cnn_channels, k, padding=k//2) + ReLU -> (B, cnn_channels, L)
        4. Transpose back to sequence-first: (B, L, cnn_channels)
        5. nn.LSTM(cnn_channels -> lstm_hidden_size, batch_first=True) -> (B, L, lstm_hidden_size)
        6. Final timestep representation: out[:, -1, :] -> (B, lstm_hidden_size)
        7. Linear(lstm_hidden_size -> dense_hidden_size) + ReLU -> (B, dense_hidden_size)
        8. Linear(dense_hidden_size -> output_size) -> (B, output_size)
    """

    architecture_id = "cnn_lstm"

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 24,
        cnn_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        dense_hidden_size: int = 32,
        output_size: int = 1,
    ) -> None:
        super().__init__(
            input_size=input_size,
            sequence_length=sequence_length,
            output_size=output_size,
        )
        if not isinstance(cnn_channels, int) or cnn_channels < 1:
            raise ValueError(f"cnn_channels must be positive; got {cnn_channels!r}.")
        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer; got {kernel_size!r}.")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError(f"stride must be a positive integer; got {stride!r}.")
        if not isinstance(lstm_hidden_size, int) or lstm_hidden_size < 1:
            raise ValueError(f"lstm_hidden_size must be positive; got {lstm_hidden_size!r}.")
        if lstm_num_layers != 1:
            raise ValueError(
                f"Primary TrafficCNNLSTM requires lstm_num_layers=1; got {lstm_num_layers!r}."
            )
        if bidirectional:
            raise ValueError("Primary TrafficCNNLSTM must be unidirectional (bidirectional=False).")
        if not isinstance(dense_hidden_size, int) or dense_hidden_size < 1:
            raise ValueError(f"dense_hidden_size must be positive; got {dense_hidden_size!r}.")

        padding = kernel_size // 2
        self.cnn_channels = cnn_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.bidirectional = bidirectional
        self.dense_hidden_size = dense_hidden_size

        self.conv1 = nn.Conv1d(
            in_channels=input_size,
            out_channels=cnn_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=1,
            bias=True,
        )
        self.relu_conv = nn.ReLU()
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            bias=True,
            dropout=0.0,
        )
        self.fc1 = nn.Linear(lstm_hidden_size, dense_hidden_size, bias=True)
        self.relu_fc = nn.ReLU()
        self.fc_out = nn.Linear(dense_hidden_size, output_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute standardized next-hour prediction (B, 1) from (B, L, F) history."""
        self.validate_input(x)
        h = x.transpose(1, 2)
        h = self.relu_conv(self.conv1(h))
        h = h.transpose(1, 2)
        seq_out, _ = self.lstm(h)
        last_hidden = seq_out[:, -1, :]
        out = self.relu_fc(self.fc1(last_hidden))
        return self.fc_out(out)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return serializable CNN-LSTM architecture hyperparameters."""
        return {
            "architecture": self.architecture_id,
            "input_size": self.input_size,
            "sequence_length": self.sequence_length,
            "cnn_channels": self.cnn_channels,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "lstm_hidden_size": self.lstm_hidden_size,
            "lstm_num_layers": self.lstm_num_layers,
            "bidirectional": self.bidirectional,
            "dense_hidden_size": self.dense_hidden_size,
            "output_size": self.output_size,
        }
