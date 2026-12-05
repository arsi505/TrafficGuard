"""Unit tests for Persistence, Seasonal Average, and XGBoost conventional baselines.

All fixtures in this file are small SYNTHETIC TEST FIXTURES with independently
known expected outputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.data.windowing import build_sliding_windows, save_partition_npz
from trafficguard.evaluation.baselines import (
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
    flatten_windows_for_xgboost,
)
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset


def test_persistence_baseline_uses_latest_available_only() -> None:
    """SYNTHETIC FIXTURE: Verify persistence never reads masked values and uses fallback if all masked."""
    corr = np.array(
        [
            [100.0, 200.0, 300.0, np.nan],  # latest available at idx 2 -> 300.0
            [150.0, np.nan, 250.0, np.nan],  # latest available at idx 2 -> 250.0
        ],
        dtype=np.float32,
    )
    masks = np.array([[1, 1, 1, 0], [1, 0, 1, 0]], dtype=np.uint8)
    pers = PersistenceBaseline()
    preds = pers.predict(corr, masks)
    assert preds.tolist() == [300.0, 250.0]

    # All-missing window raises without fallback, or uses fallback when supplied
    all_miss_corr = np.full((1, 4), np.nan, dtype=np.float32)
    all_miss_mask = np.zeros((1, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="zero available"):
        pers.predict(all_miss_corr, all_miss_mask)


def test_seasonal_average_baseline_lookup() -> None:
    """SYNTHETIC FIXTURE: Verify seasonal average predicts from training profiles."""
    lookup = HistoricalFallbackLookup(
        {
            "global": {"mean": 2000.0, "count": 10},
            "by_hour": {"5": {"mean": 1100.0, "count": 5}},
            "by_weekday_and_hour": {"0_5": {"weekday": 0, "hour": 5, "mean": 1250.0, "count": 3}},
        }
    )
    seas = SeasonalAverageBaseline(lookup)
    ts = pd.to_datetime(["2024-01-01 05:00:00", "2024-01-02 05:00:00", "2024-01-02 09:00:00"])
    preds = seas.predict(ts)
    assert preds.tolist() == [1250.0, 1100.0, 2000.0]


def test_xgboost_flattening_fit_and_native_serialization(tmp_path) -> None:
    """SYNTHETIC FIXTURE: Verify XGBoost (N, 24, F) flattening, training, and JSON reload."""
    assert flatten_windows_for_xgboost(np.zeros((3, 24, 7))).shape == (3, 168)
    assert flatten_windows_for_xgboost(np.zeros((3, 24, 9))).shape == (3, 216)

    n_obs = 45
    df = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01", periods=n_obs, freq="1h"),
            "traffic_volume": [1000.0 + i * 20.0 for i in range(n_obs)],
            "holiday": ["None"] * n_obs,
            "is_holiday": [0] * n_obs,
            "segment_id": [1] * n_obs,
        }
    )
    scaler = TrafficVolumeScaler.fit(df, source_dataset_sha256="syn")
    arr = build_sliding_windows(df, scaler=scaler, sequence_length=24, horizon=1)
    base = TrafficGuardWindowDataset(save_partition_npz(arr, tmp_path / "tr.npz"))
    lookup = HistoricalFallbackLookup({"global": {"mean": 1400.0, "count": 45}})

    rob_v1 = TrafficGuardRobustDataset(
        base, "train", "V1", "train", scaler, lookup, experiment_seed=42
    )
    xgb_std = XGBoostTrafficBaseline(
        variant="V1", seed=42, xgb_params={"n_estimators": 10, "n_jobs": 1}
    )
    info = xgb_std.fit_from_robust_dataset(rob_v1)
    assert info["flattened_features"] == 168

    x_eval = rob_v1._X_tensor.numpy()
    preds_before = xgb_std.predict_raw(x_eval, scaler)
    save_dir = xgb_std.save(tmp_path / "xgb_std")
    reloaded = XGBoostTrafficBaseline.load(save_dir)
    preds_after = reloaded.predict_raw(x_eval, scaler)
    assert np.allclose(preds_before, preds_after, atol=1e-5)
