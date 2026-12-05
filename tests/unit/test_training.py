"""Unit tests for Phase D6 metrics, device selection, early stopping, checkpointing, and lifecycle.

All fixtures in this file are small SYNTHETIC TEST FIXTURES with independently
verifiable expected outcomes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from trafficguard.evaluation.metrics import (
    MetricAccumulator,
    compute_regression_metrics,
    compute_relative_robustness_degradation,
    compute_worst_case_mae,
    validate_predictions_and_targets,
)
from trafficguard.models import build_model
from trafficguard.training.checkpointing import (
    atomic_torch_save,
    capture_rng_states,
    load_verified_checkpoint,
    restore_rng_states,
)
from trafficguard.training.device import resolve_device
from trafficguard.training.early_stopping import EarlyStopping
from trafficguard.training.experiment import (
    build_run_identity,
    resolve_checkpoint_dir,
)
from trafficguard.training.history import HISTORY_COLUMNS, TrainingHistory


def test_regression_metrics_and_accumulator() -> None:
    """SYNTHETIC FIXTURE: Verify MAE, RMSE, MSE, signed error, degradation, and uneven batching."""
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 280.0, -10.0])
    # Errors (pred - true): [+10, -10, -20, -410] -> abs: [10, 10, 20, 410] -> sum=450, MAE=112.5
    # Sq: [100, 100, 400, 168100] -> sum=168700, mean=42175, RMSE=sqrt(42175)
    m = compute_regression_metrics(y_true, y_pred)
    assert m["sample_count"] == 4
    assert m["mae"] == pytest.approx(112.5)
    assert m["rmse"] == pytest.approx(np.sqrt(42175.0))
    assert m["mse_squared_units"] == pytest.approx(42175.0)
    assert m["signed_mean_error"] == pytest.approx((-430.0) / 4.0)
    assert m["negative_prediction_count"] == 1
    assert m["negative_prediction_pct"] == pytest.approx(25.0)

    # Uneven batching: 3 samples + 1 sample must match full-array MAE & RMSE
    acc = MetricAccumulator()
    acc.update(y_true[:3], y_pred[:3], y_true[:3], y_pred[:3])
    acc.update(y_true[3:], y_pred[3:], y_true[3:], y_pred[3:])
    agg = acc.compute()
    assert agg["sample_count"] == 4
    assert agg["mae"] == pytest.approx(m["mae"])
    assert agg["rmse"] == pytest.approx(m["rmse"])

    assert compute_relative_robustness_degradation(120.0, 100.0) == pytest.approx(20.0)
    assert compute_relative_robustness_degradation(120.0, 0.0) is None
    assert compute_worst_case_mae({"a": 10.0, "b": 42.0}) == {
        "worst_scenario_id": "b",
        "worst_mae": 42.0,
    }


def test_metric_validation_rejects_mismatches_and_nonfinite() -> None:
    """SYNTHETIC FIXTURE: Reject mismatched shapes, broadcasting, NaN, and Inf."""
    with pytest.raises(ValueError):
        validate_predictions_and_targets(np.ones((4, 2)), np.ones((4, 1)))
    with pytest.raises(ValueError):
        validate_predictions_and_targets(np.ones(4), np.ones(3))
    with pytest.raises(ValueError):
        validate_predictions_and_targets(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        validate_predictions_and_targets(np.array([1.0, 2.0]), np.array([1.0, np.inf]))


def test_device_resolution() -> None:
    """Verify auto/cpu/invalid device resolution rules."""
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_early_stopping_ties_patience_and_state_roundtrip() -> None:
    """SYNTHETIC FIXTURE: Verify strict < improvement, tie preservation, and patience=5 stop."""
    es = EarlyStopping(patience=5, min_delta=0.0, mode="min")
    assert es.step(0, 100.0, clean_val_mae=80.0) is True
    assert es.best_epoch == 0
    # Tie must NOT replace earliest best epoch and DOES increment patience counter
    assert es.step(1, 100.0, clean_val_mae=75.0) is False
    assert es.best_epoch == 0
    assert es.counter == 1

    # Improvement resets counter
    assert es.step(2, 95.0, clean_val_mae=70.0) is True
    assert es.best_epoch == 2
    assert es.counter == 0

    # 5 consecutive non-improving epochs trigger stop
    for ep in range(3, 8):
        assert es.step(ep, 96.0) is False
    assert es.should_stop is True
    assert es.best_epoch == 2
    assert es.best_score == pytest.approx(95.0)

    state = es.state_dict()
    es2 = EarlyStopping(patience=2)
    es2.load_state_dict(state)
    assert es2.state_dict() == state


def test_checkpoint_save_compatibility_and_rng_restoration(tmp_path) -> None:
    """SYNTHETIC FIXTURE: Verify atomic checkpointing, weights_only=True, and mismatch guards."""
    model = build_model("cnn", "v4")
    gen = torch.Generator().manual_seed(42)
    rng_states = capture_rng_states(gen)
    payload = {
        "model_state_dict": model.state_dict(),
        "architecture_config": model.get_architecture_config(),
        "version": "V4",
        "feature_names": [
            "traffic_volume",
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "is_weekend",
            "is_holiday",
            "observation_mask",
            "staleness",
        ],
        "seed": 42,
        "preprocessing_fingerprint": "fp_a",
        "validation_protocol_fingerprint": "vfp_a",
        "rng_states": rng_states,
    }
    ckpt = atomic_torch_save(payload, tmp_path / "best_model.pt")
    loaded = load_verified_checkpoint(
        ckpt,
        expected_architecture="cnn",
        expected_version="V4",
        expected_preprocessing_fingerprint="fp_a",
        expected_validation_fingerprint="vfp_a",
        expected_seed=42,
    )
    assert loaded["seed"] == 42
    restore_rng_states(loaded["rng_states"], dataloader_generator=gen)

    with pytest.raises(ValueError, match="Architecture mismatch"):
        load_verified_checkpoint(ckpt, expected_architecture="lstm")
    with pytest.raises(ValueError, match="Version mismatch"):
        load_verified_checkpoint(ckpt, expected_version="V1")
    with pytest.raises(ValueError, match="Preprocessing fingerprint mismatch"):
        load_verified_checkpoint(ckpt, expected_preprocessing_fingerprint="wrong")
    with pytest.raises(ValueError, match="Seed mismatch"):
        load_verified_checkpoint(ckpt, expected_seed=123)


def test_history_and_experiment_identity_isolation(tmp_path) -> None:
    """Verify TrainingHistory persistence and pilot/production namespace separation."""
    hist = TrainingHistory()
    row = dict.fromkeys(HISTORY_COLUMNS, 0.0)
    row["epoch"] = 0
    row["is_best_checkpoint"] = True
    row["early_stopping_counter"] = 0
    hist.append(row)
    csv_p, json_p = hist.save(tmp_path)
    assert csv_p.is_file() and json_p.is_file()

    cfg = {"training": {"lr": 0.001}, "models": {"cnn": {"channels": [32, 64]}}}
    id_pilot = build_run_identity("cnn", "v4", 42, "pilot", cfg, "pfp", "vfp")
    id_prod = build_run_identity("cnn", "v4", 42, "production", cfg, "pfp", "vfp")
    assert id_pilot["run_id"] != id_prod["run_id"]

    dir_pilot = resolve_checkpoint_dir("cnn", "v4", 42, mode="pilot")
    dir_prod = resolve_checkpoint_dir("cnn", "v4", 42, mode="production")
    assert "pilot" in dir_pilot.parts
    assert "production" in dir_prod.parts
    assert dir_pilot != dir_prod
