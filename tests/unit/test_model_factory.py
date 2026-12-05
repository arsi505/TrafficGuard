"""Unit tests for the centralized TrafficGuard model factory."""

from __future__ import annotations

import pytest

from trafficguard.models import (
    TrafficCNN,
    TrafficCNNLSTM,
    TrafficLSTM,
    build_model,
    build_model_from_metadata,
)


def test_factory_builds_expected_classes_and_feature_counts() -> None:
    """Verify factory maps (architecture, version) to correct classes and feature dims."""
    assert isinstance(build_model("cnn", "v1"), TrafficCNN)
    assert isinstance(build_model("lstm", "v2"), TrafficLSTM)
    assert isinstance(build_model("cnn_lstm", "v3"), TrafficCNNLSTM)

    assert build_model("cnn", "v1").input_size == 7
    assert build_model("cnn", "v2").input_size == 7
    assert build_model("lstm", "v3").input_size == 8
    assert build_model("cnn_lstm", "v4").input_size == 9


def test_factory_rejects_invalid_inputs_and_missing_config() -> None:
    """Verify factory raises clear errors on invalid architecture, version, or config."""
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("transformer", "v1")
    with pytest.raises(ValueError, match="Unknown experimental version"):
        build_model("cnn", "v5")
    with pytest.raises(TypeError):
        build_model(123, "v1")  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        build_model("cnn", "v1", config={"forecasting": {"sequence_length": 24}, "models": {}})
    with pytest.raises(KeyError):
        build_model_from_metadata({"input_size": 7})
    with pytest.raises(ValueError, match="Unsupported serialized architecture"):
        build_model_from_metadata({"architecture": "gru"})
