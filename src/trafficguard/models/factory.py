"""Centralized model factory for TrafficGuard architectures and V1-V4 variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trafficguard.models.base import TrafficForecastModel
from trafficguard.models.cnn import TrafficCNN
from trafficguard.models.cnn_lstm import TrafficCNNLSTM
from trafficguard.models.lstm import TrafficLSTM
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.utils.config import load_config

SUPPORTED_ARCHITECTURES: tuple[str, ...] = ("cnn", "lstm", "cnn_lstm")
SUPPORTED_VERSIONS: tuple[str, ...] = ("v1", "v2", "v3", "v4")


def _resolve_config(config: dict[str, Any] | str | Path | None) -> dict[str, Any]:
    """Normalize config input into a configuration mapping."""
    if config is None:
        return load_config()
    if isinstance(config, (str, Path)):
        return load_config(config)
    if isinstance(config, dict):
        return config
    raise TypeError(f"Unsupported config type: {type(config).__name__}.")


def build_model(
    architecture: str,
    version: str,
    config: dict[str, Any] | str | Path | None = None,
) -> TrafficForecastModel:
    """Construct a validated TrafficGuard neural network for (architecture, version)."""
    if not isinstance(architecture, str):
        raise TypeError(f"architecture must be a string; got {type(architecture).__name__}.")
    arch_key = architecture.strip().lower()
    if arch_key not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {architecture!r}; expected {SUPPORTED_ARCHITECTURES}."
        )

    if not isinstance(version, str):
        raise TypeError(f"version must be a string; got {type(version).__name__}.")
    ver_key = version.strip().upper()
    version_spec = get_version_spec(ver_key)
    input_size = version_spec.num_features

    cfg = _resolve_config(config)
    if "forecasting" not in cfg or "sequence_length" not in cfg["forecasting"]:
        raise KeyError("Configuration must define forecasting.sequence_length.")
    sequence_length = int(cfg["forecasting"]["sequence_length"])

    models_cfg = cfg.get("models", {})
    if arch_key not in models_cfg:
        raise KeyError(f"Configuration missing architecture block models.{arch_key}.")
    arch_cfg = models_cfg[arch_key]

    if arch_key == "cnn":
        return TrafficCNN(
            input_size=input_size,
            sequence_length=sequence_length,
            channels=arch_cfg["channels"],
            kernel_size=int(arch_cfg["kernel_size"]),
            stride=int(arch_cfg["stride"]),
            dense_hidden_size=int(arch_cfg["dense_hidden_size"]),
            output_size=int(arch_cfg["output_size"]),
        )
    if arch_key == "lstm":
        return TrafficLSTM(
            input_size=input_size,
            sequence_length=sequence_length,
            hidden_size=int(arch_cfg["hidden_size"]),
            num_layers=int(arch_cfg["num_layers"]),
            bidirectional=bool(arch_cfg["bidirectional"]),
            dense_hidden_size=int(arch_cfg["dense_hidden_size"]),
            output_size=int(arch_cfg["output_size"]),
        )
    return TrafficCNNLSTM(
        input_size=input_size,
        sequence_length=sequence_length,
        cnn_channels=int(arch_cfg["cnn_channels"]),
        kernel_size=int(arch_cfg["kernel_size"]),
        stride=int(arch_cfg.get("stride", 1)),
        lstm_hidden_size=int(arch_cfg["lstm_hidden_size"]),
        lstm_num_layers=int(arch_cfg["lstm_num_layers"]),
        bidirectional=bool(arch_cfg["bidirectional"]),
        dense_hidden_size=int(arch_cfg["dense_hidden_size"]),
        output_size=int(arch_cfg["output_size"]),
    )


def build_model_from_metadata(arch_config: dict[str, Any]) -> TrafficForecastModel:
    """Reconstruct a TrafficForecastModel from serialized get_architecture_config() metadata."""
    if "architecture" not in arch_config:
        raise KeyError("Serialized architecture metadata must contain 'architecture'.")
    arch_key = str(arch_config["architecture"]).strip().lower()
    if arch_key not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported serialized architecture {arch_key!r}.")

    kwargs = {k: v for k, v in arch_config.items() if k != "architecture"}
    if arch_key == "cnn":
        return TrafficCNN(**kwargs)
    if arch_key == "lstm":
        return TrafficLSTM(**kwargs)
    return TrafficCNNLSTM(**kwargs)
