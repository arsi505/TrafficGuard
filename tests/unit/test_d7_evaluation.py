"""Unit tests for Phase D7 statistical aggregation, ablation, robustness, and result storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trafficguard.evaluation.ablation import compute_ablation_analysis
from trafficguard.evaluation.aggregation import (
    aggregate_macro_conditions,
    aggregate_test_metrics,
    summarize_run_macro_conditions,
)
from trafficguard.evaluation.metrics import compute_relative_robustness_degradation
from trafficguard.evaluation.result_store import (
    load_run_predictions,
    load_test_shared_context,
    save_run_predictions,
    save_test_shared_context,
)
from trafficguard.evaluation.robustness_analysis import compute_robustness_degradation_table


def _synthetic_per_run_df() -> pd.DataFrame:
    """Create minimal synthetic 3-seed x 4-version x 3-scenario test table."""
    rows = []
    scenarios = [
        ("clean", "clean", 0, False),
        ("recent_k12", "recent", 12, False),
        ("two_burst_k12", "two_burst", 12, True),
    ]
    base_mae = {"V1": 100.0, "V2": 85.0, "V3": 78.0, "V4": 70.0}
    for ver in ("V1", "V2", "V3", "V4"):
        for seed, offset in ((42, 0.0), (123, 2.0), (2026, -2.0)):
            rid = f"cnn_lstm_{ver}_seed{seed}"
            for sid, pat, k, is_held in scenarios:
                penalty = 0.0 if sid == "clean" else (40.0 if ver == "V1" else 15.0)
                mae = base_mae[ver] + offset + penalty
                rows.append(
                    {
                        "run_id": rid,
                        "model_kind": "neural",
                        "architecture": "cnn_lstm",
                        "version": ver,
                        "seed": seed,
                        "scenario_id": sid,
                        "pattern": pat,
                        "missing_count": k,
                        "is_held_out": is_held,
                        "mae": mae,
                        "rmse": mae * 1.3,
                        "signed_mean_error": -1.0,
                        "negative_prediction_pct": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def test_aggregate_test_metrics_uses_sample_std_ddof1() -> None:
    """Seed aggregation must compute exact mean, median, min, max, and ddof=1 SD."""
    df = _synthetic_per_run_df()
    agg = aggregate_test_metrics(df)
    v4_clean = agg[(agg["version"] == "V4") & (agg["scenario_id"] == "clean")].iloc[0]
    assert int(v4_clean["n_seeds"]) == 3
    assert v4_clean["mae_mean"] == pytest.approx(70.0)
    assert v4_clean["mae_std"] == pytest.approx(np.std([70.0, 72.0, 68.0], ddof=1))
    assert v4_clean["mae_median"] == pytest.approx(70.0)
    assert v4_clean["mae_min"] == pytest.approx(68.0)
    assert v4_clean["mae_max"] == pytest.approx(72.0)


def test_ablation_paired_seed_deltas_and_win_counts() -> None:
    """Seed-matched paired deltas must match exact version differences and 3/3 win counts."""
    df = _synthetic_per_run_df()
    abl = compute_ablation_analysis(df)
    sub = abl[(abl["slice"] == "primary_outages") & (abl["transition"] == "V1_to_V4")].iloc[0]
    # V1 primary outage = 140 + offset; V4 primary outage = 85 + offset -> delta = -55.0 all 3 seeds
    assert sub["delta_mae_mean"] == pytest.approx(-55.0)
    assert sub["delta_mae_std"] == pytest.approx(0.0)
    assert int(sub["seed_wins_for_to_version"]) == 3
    assert bool(sub["improved_all_seeds"]) is True


def test_macro_and_degradation_calculations() -> None:
    """Macro summaries and relative robustness degradation must agree with per-run clean MAE."""
    df = _synthetic_per_run_df()
    macro_runs = summarize_run_macro_conditions(df)
    macro_agg = aggregate_macro_conditions(macro_runs)
    degrad = compute_robustness_degradation_table(df)
    v1_rec = degrad[(degrad["version"] == "V1") & (degrad["scenario_id"] == "recent_k12")].iloc[0]
    expected_rel = np.mean(
        [
            compute_relative_robustness_degradation(140.0 + off, 100.0 + off)
            for off in (0.0, 2.0, -2.0)
        ]
    )
    assert v1_rec["relative_degradation_pct_mean"] == pytest.approx(expected_rel)
    assert len(macro_agg) == 4


def test_pickle_free_result_store_roundtrip(tmp_path: Path) -> None:
    """Prediction and shared target context .npz files must reload cleanly with allow_pickle=False."""
    p_dir = tmp_path / "predictions"
    sample_ids = np.array([10, 11, 12], dtype=np.int64)
    ts = np.array(
        ["2018-01-01T00:00:00", "2018-01-01T01:00:00", "2018-01-01T02:00:00"], dtype="datetime64[s]"
    )
    y_raw = np.array([1200.0, 1300.0, 1400.0], dtype=np.float64)
    y_norm = np.array([-1.0, -0.9, -0.8], dtype=np.float64)
    save_test_shared_context(p_dir, sample_ids, ts, y_raw, y_norm)

    preds = np.array([[1190.5, 1310.25, 1390.0], [1100.0, 1200.0, 1250.0]], dtype=np.float32)
    save_run_predictions(p_dir, "demo_run", ["clean", "recent_k12"], preds)

    ctx = load_test_shared_context(predictions_dir=p_dir)
    assert np.array_equal(ctx["sample_ids"], sample_ids)
    assert np.allclose(ctx["y_true_raw"], y_raw, atol=1e-2)

    loaded = load_run_predictions("demo_run", scenario_id="recent_k12", predictions_dir=p_dir)
    assert np.allclose(loaded["y_pred_raw"], preds[1], atol=1e-4)
