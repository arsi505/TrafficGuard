"""Integration tests verifying Phase D7 scientific artifacts, protocol integrity, and zero leakage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trafficguard.evaluation.experiment_runner import verify_pre_d7_integrity
from trafficguard.utils.config import load_config, resolve_project_path


@pytest.mark.integration
def test_pre_d7_scientific_fingerprints_and_registry() -> None:
    """Verify raw SHA-256, D3 preprocessing, D4 scenarios, D6 validation protocol, and 924 registry plan."""
    report = verify_pre_d7_integrity("configs/default.yaml")
    assert report["verified"] is True
    assert report["test_sample_count"] == 7662
    assert report["counts"]["neural_runs"] == 36
    assert report["counts"]["baseline_definitions"] == 8
    assert report["counts"]["neural_total_evaluations"] == 756
    assert report["counts"]["baseline_total_evaluations"] == 168


@pytest.mark.integration
def test_d7_executed_outputs_consistency() -> None:
    """When D7 has executed, validate lock, 924 rows, pickle-free predictions, and verification report."""
    cfg = load_config("configs/default.yaml")
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    per_run_path = metrics_dir / "test_metrics_per_run.csv"
    verif_path = metrics_dir / "experiment_verification.json"
    if not per_run_path.is_file() or not verif_path.is_file():
        pytest.skip("D7 production outputs not yet generated.")

    lock = json.loads((metrics_dir / "experiment_protocol_lock.json").read_text(encoding="utf-8"))
    val_sel = json.loads(
        (metrics_dir / "validation_model_selection.json").read_text(encoding="utf-8")
    )
    verif = json.loads(verif_path.read_text(encoding="utf-8"))
    assert verif["overall_passed"] is True
    assert lock["expected_counts"]["logical_predictions_total"] == 7079688
    assert "selected_family" in val_sel

    df = pd.read_csv(per_run_path)
    assert len(df) == 924
    assert int(df["sample_count"].unique().tolist()[0]) == 7662
    assert np.isfinite(df[["mae", "rmse", "mse_squared_units"]].to_numpy()).all()
    assert Path(
        resolve_project_path(cfg["paths"]["predictions"]) / "test_shared_context.npz"
    ).is_file()
