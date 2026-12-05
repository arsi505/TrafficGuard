"""Unit tests for D3 preprocessing, features, splitting, scaling, windowing, and PyTorch Dataset.

All datasets constructed in this file are small SYNTHETIC TEST FIXTURES with
independently verifiable expected outcomes; they do not represent real traffic
observations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from trafficguard.data.dataset import TrafficGuardWindowDataset, create_dataloader
from trafficguard.data.features import (
    STANDARD_FEATURE_ORDER,
    build_standard_feature_matrix,
    compute_calendar_features,
)
from trafficguard.data.preprocessing import clean_and_consolidate_traffic
from trafficguard.data.scaling import (
    TrafficVolumeScaler,
    compute_historical_profiles,
)
from trafficguard.data.schema import EXPECTED_COLUMNS
from trafficguard.data.splitting import split_chronologically
from trafficguard.data.windowing import build_sliding_windows, save_partition_npz


def _make_raw_synthetic(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Construct a synthetic 9-column raw DataFrame."""
    base = {
        "holiday": "None",
        "temp": 285.0,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20,
        "weather_main": "Clouds",
        "weather_description": "few clouds",
        "date_time": "2020-01-01 00:00:00",
        "traffic_volume": 1000,
    }
    return pd.DataFrame([{**base, **r} for r in rows], columns=list(EXPECTED_COLUMNS))


def test_cleaning_consolidation_zeros_weather_and_holidays(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify dedup, conflict exclusion, zero retention, and holiday resolution."""
    df = _make_raw_synthetic(
        [
            # Exact duplicate pair at 00:00 with valid zero traffic and invalid weather temp=0
            {
                "date_time": "2020-01-01 00:00:00",
                "traffic_volume": 0,
                "temp": 0.0,
                "holiday": "New Years Day",
            },
            {
                "date_time": "2020-01-01 00:00:00",
                "traffic_volume": 0,
                "temp": 0.0,
                "holiday": "New Years Day",
            },
            # Repeated timestamp at 01:00 with disagreeing holiday labels -> deterministic resolution
            {
                "date_time": "2020-01-01 01:00:00",
                "traffic_volume": 200,
                "holiday": "None",
                "weather_main": "Rain",
            },
            {
                "date_time": "2020-01-01 01:00:00",
                "traffic_volume": 200,
                "holiday": "New Years Day",
                "weather_main": "Mist",
            },
            # Conflicting traffic at 02:00 -> excluded
            {"date_time": "2020-01-01 02:00:00", "traffic_volume": 300},
            {"date_time": "2020-01-01 02:00:00", "traffic_volume": 700},
            # Clean row at 03:00 after gap (new segment_id)
            {"date_time": "2020-01-01 03:00:00", "traffic_volume": 400, "rain_1h": 9999.0},
        ]
    )
    out_csv = tmp_path / "traffic_cleaned.csv"
    cleaned, report = clean_and_consolidate_traffic(df, interim_output_path=out_csv)

    assert out_csv.is_file()
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["conflicting_timestamp_groups_excluded"] == 1
    assert len(report["holiday_discrepancies_resolved"]) == 1
    assert report["final_unique_timestamps"] == 3
    assert report["zero_traffic_observations_retained"] == 1
    assert cleaned["traffic_volume"].tolist() == [0.0, 200.0, 400.0]
    assert cleaned["holiday"].tolist() == ["New Years Day", "New Years Day", "None"]
    assert cleaned["is_holiday"].tolist() == [1, 1, 0]
    assert cleaned["segment_id"].tolist() == [1, 1, 2]


def test_cyclical_and_weekend_feature_correctness() -> None:
    """SYNTHETIC FIXTURE: Verify exact cyclical trig values, weekend flags, and feature order."""
    ts = pd.Series(
        pd.to_datetime(
            [
                "2024-01-01 00:00:00",  # Monday (0), hour 0
                "2024-01-01 06:00:00",  # Monday (0), hour 6
                "2024-01-06 12:00:00",  # Saturday (5), hour 12
                "2024-01-07 18:00:00",  # Sunday (6), hour 18
            ]
        )
    )
    hol = pd.Series(["New Years Day", "None", "None", "None"])
    cal = compute_calendar_features(ts, hol)

    assert cal["hour_sin"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert cal["hour_cos"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert cal["hour_sin"].iloc[1] == pytest.approx(1.0, abs=1e-6)
    assert cal["hour_cos"].iloc[1] == pytest.approx(0.0, abs=1e-6)
    assert cal["hour_sin"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert cal["hour_cos"].iloc[2] == pytest.approx(-1.0, abs=1e-6)
    assert cal["hour_sin"].iloc[3] == pytest.approx(-1.0, abs=1e-6)
    assert cal["is_weekend"].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert cal["is_holiday"].tolist() == [1.0, 0.0, 0.0, 0.0]

    df = pd.DataFrame({"date_time": ts, "holiday": hol})
    mat = build_standard_feature_matrix(
        df=df,
        scaled_traffic_volume=np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32),
        expected_feature_order=STANDARD_FEATURE_ORDER,
    )
    assert mat.shape == (4, 7)
    assert mat.dtype == np.float32
    assert mat[:, 0].tolist() == [-1.0, 0.0, 1.0, 2.0]

    with pytest.raises(ValueError):
        build_standard_feature_matrix(
            df=df,
            scaled_traffic_volume=np.zeros(4, dtype=np.float32),
            expected_feature_order=("hour_sin", "traffic_volume"),
        )


def test_scaler_round_trip_persistence_and_error_guards(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify population std (ddof=0), round-trip, and zero-variance errors."""
    train_df = pd.DataFrame(
        {
            "date_time": pd.date_range("2020-01-01", periods=4, freq="1h"),
            "traffic_volume": [10.0, 20.0, 30.0, 40.0],
        }
    )
    scaler = TrafficVolumeScaler.fit(train_df, source_dataset_sha256="abc123")
    assert scaler.training_mean == pytest.approx(25.0)
    assert scaler.training_std == pytest.approx(np.sqrt(125.0))
    assert scaler.std_ddof == 0

    arr = np.array([10.0, 25.0, 40.0], dtype=np.float32)
    z = scaler.transform(arr)
    restored = scaler.inverse_transform(z)
    assert np.allclose(restored, arr, atol=1e-5)

    saved = scaler.save(tmp_path / "scaler.json")
    loaded = TrafficVolumeScaler.load(saved)
    assert loaded.training_mean == scaler.training_mean
    assert loaded.training_std == scaler.training_std

    const_df = pd.DataFrame(
        {
            "date_time": pd.date_range("2020-01-01", periods=3, freq="1h"),
            "traffic_volume": [5.0, 5.0, 5.0],
        }
    )
    with pytest.raises(ValueError, match="Invalid training scaler"):
        TrafficVolumeScaler.fit(const_df, source_dataset_sha256="abc")

    nan_df = pd.DataFrame(
        {
            "date_time": pd.date_range("2020-01-01", periods=2, freq="1h"),
            "traffic_volume": [5.0, float("nan")],
        }
    )
    with pytest.raises(ValueError, match="NaN"):
        TrafficVolumeScaler.fit(nan_df, source_dataset_sha256="abc")


def test_historical_profiles_and_splitting() -> None:
    """SYNTHETIC FIXTURE: Verify chronological split boundaries and training-only profiles."""
    cleaned = pd.DataFrame(
        {
            "date_time": pd.date_range("2020-01-01 00:00:00", periods=10, freq="1h"),
            "traffic_volume": [float(i * 100) for i in range(10)],
            "holiday": ["None"] * 10,
            "is_holiday": [0] * 10,
            "segment_id": [1] * 10,
        }
    )
    splits = split_chronologically(cleaned, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    assert len(splits.train) == 6
    assert len(splits.validation) == 2
    assert len(splits.test) == 2
    assert splits.train["date_time"].max() < splits.validation["date_time"].min()
    assert splits.validation["date_time"].max() < splits.test["date_time"].min()

    profiles = compute_historical_profiles(splits.train, source_dataset_sha256="deadbeef")
    assert profiles["global"]["count"] == 6
    assert profiles["global"]["mean"] == pytest.approx(250.0)
    assert profiles["by_hour"]["0"]["mean"] == pytest.approx(0.0)
    assert profiles["by_weekday_and_hour"]["2_5"]["mean"] == pytest.approx(500.0)


def test_sliding_windows_gap_blocking_npz_and_pytorch_dataset(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify horizon alignment, gap rejection, no-pickle NPZ, and DataLoader."""
    # Segment 1: 6 consecutive hours (00..05), gap at 06, Segment 2: 4 hours (07..10)
    ts = list(pd.date_range("2020-01-01 00:00:00", periods=6, freq="1h")) + list(
        pd.date_range("2020-01-01 07:00:00", periods=4, freq="1h")
    )
    df = pd.DataFrame(
        {
            "date_time": ts,
            "traffic_volume": [float(i * 10 + 100) for i in range(10)],
            "holiday": ["None"] * 10,
            "is_holiday": [0] * 10,
            "segment_id": [1] * 6 + [2] * 4,
        }
    )
    scaler = TrafficVolumeScaler.fit(df, source_dataset_sha256="synthetic")

    # With L=3, H=1: Seg 1 (len 6) yields 6-3=3 windows (targets at 03,04,05);
    # Seg 2 (len 4) yields 4-3=1 window (target at 10) -> total 4 windows, none crossing gap!
    arrays = build_sliding_windows(df, scaler=scaler, sequence_length=3, horizon=1)
    assert arrays.X.shape == (4, 3, 7)
    assert arrays.X.dtype == np.float32
    assert arrays.y.shape == (4, 1)
    assert arrays.y_raw.shape == (4, 1)
    assert arrays.traffic_raw.shape == (4, 3)

    # First window targets 03:00 (130.0), input history [00:00, 01:00, 02:00] -> [100, 110, 120]
    assert arrays.y_raw[0, 0] == pytest.approx(130.0)
    assert arrays.traffic_raw[0].tolist() == [100.0, 110.0, 120.0]
    assert str(arrays.window_start_timestamps[0]) == "2020-01-01T00:00:00"
    assert str(arrays.window_end_timestamps[0]) == "2020-01-01T02:00:00"
    assert str(arrays.target_timestamps[0]) == "2020-01-01T03:00:00"

    # Last window belongs strictly to segment 2 (07,08,09 -> 10)
    assert str(arrays.window_start_timestamps[3]) == "2020-01-01T07:00:00"
    assert str(arrays.target_timestamps[3]) == "2020-01-01T10:00:00"

    npz_path = save_partition_npz(arrays, tmp_path / "part.npz")
    with np.load(npz_path, allow_pickle=False) as loaded_npz:
        assert set(loaded_npz.files) == set(TrafficGuardWindowDataset.REQUIRED_KEYS)

    ds = TrafficGuardWindowDataset(npz_path, expected_sequence_length=3, expected_num_features=7)
    assert len(ds) == 4
    x0, y0 = ds[0]
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.float32
    assert x0.shape == (3, 7)
    assert y0.shape == (1,)

    loader = create_dataloader(ds, batch_size=2, shuffle=False, num_workers=0, device="cpu")
    bx, by = next(iter(loader))
    assert bx.shape == (2, 3, 7)
    assert by.shape == (2, 1)
