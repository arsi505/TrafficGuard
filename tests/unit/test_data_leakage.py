"""Mandatory data-leakage prevention regression tests for Phase D3.

All tests in this module use small SYNTHETIC TEST FIXTURES to verify strict
temporal, scaling, and partition-isolation invariants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trafficguard.data.preprocessing import clean_and_consolidate_traffic
from trafficguard.data.scaling import TrafficVolumeScaler, compute_historical_profiles
from trafficguard.data.schema import EXPECTED_COLUMNS
from trafficguard.data.splitting import split_chronologically
from trafficguard.data.windowing import build_sliding_windows


def _make_contiguous_synthetic(
    n_hours: int = 120,
    val_offset: float = 0.0,
    test_offset: float = 0.0,
    drop_hour_idx: int | None = None,
) -> pd.DataFrame:
    """Create a synthetic raw dataset with optional controlled val/test target perturbations."""
    timestamps = pd.date_range("2021-01-01 00:00:00", periods=n_hours, freq="1h")
    rows = []
    train_cut = int(n_hours * 0.60)
    val_cut = int(n_hours * 0.80)

    for idx, ts in enumerate(timestamps):
        if drop_hour_idx is not None and idx == drop_hour_idx:
            continue
        base_val = 1000.0 + float(idx * 5)
        if idx >= val_cut:
            base_val += test_offset
        elif idx >= train_cut:
            base_val += val_offset
        rows.append(
            {
                "holiday": "None",
                "temp": 285.0,
                "rain_1h": 0.0,
                "snow_1h": 0.0,
                "clouds_all": 10,
                "weather_main": "Clear",
                "weather_description": "sky is clear",
                "date_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "traffic_volume": int(base_val),
            }
        )
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


def test_leakage_target_never_in_history_and_strictly_follows_inputs() -> None:
    """Leakage checks 1 & 2: Target never appears in input and strictly follows all inputs."""
    raw = _make_contiguous_synthetic(n_hours=100)
    cleaned, _ = clean_and_consolidate_traffic(raw)
    splits = split_chronologically(cleaned)
    scaler = TrafficVolumeScaler.fit(splits.train, source_dataset_sha256="syn")
    arr = build_sliding_windows(splits.train, scaler=scaler, sequence_length=24, horizon=1)

    assert len(arr.target_timestamps) > 0
    for i in range(len(arr.target_timestamps)):
        assert arr.window_start_timestamps[i] < arr.window_end_timestamps[i]
        assert arr.window_end_timestamps[i] < arr.target_timestamps[i]
        assert (arr.target_timestamps[i] - arr.window_end_timestamps[i]) == np.timedelta64(1, "h")
        assert (arr.window_end_timestamps[i] - arr.window_start_timestamps[i]) == np.timedelta64(
            23, "h"
        )
        # Ensure target value is not accidentally copied into the last input slot unless coincident
        assert arr.y_raw[i, 0] != arr.traffic_raw[i, -1]


def test_leakage_no_cross_boundary_or_cross_partition_contamination() -> None:
    """Leakage checks 3 & 4: Windows never cross split boundaries; train excludes val/test ts."""
    raw = _make_contiguous_synthetic(n_hours=150)
    cleaned, _ = clean_and_consolidate_traffic(raw)
    splits = split_chronologically(cleaned)
    scaler = TrafficVolumeScaler.fit(splits.train, source_dataset_sha256="syn")

    tr = build_sliding_windows(splits.train, scaler=scaler, sequence_length=24, horizon=1)
    va = build_sliding_windows(splits.validation, scaler=scaler, sequence_length=24, horizon=1)
    te = build_sliding_windows(splits.test, scaler=scaler, sequence_length=24, horizon=1)

    train_ts_set = set(splits.train["date_time"].to_numpy(dtype="datetime64[s]"))
    val_ts_set = set(splits.validation["date_time"].to_numpy(dtype="datetime64[s]"))
    test_ts_set = set(splits.test["date_time"].to_numpy(dtype="datetime64[s]"))

    # Every train window start, end, and target belongs exclusively to train_ts_set
    assert set(tr.window_start_timestamps).issubset(train_ts_set)
    assert set(tr.window_end_timestamps).issubset(train_ts_set)
    assert set(tr.target_timestamps).issubset(train_ts_set)
    assert set(tr.target_timestamps).isdisjoint(val_ts_set | test_ts_set)

    # Validation and test windows stay strictly inside their own partitions
    assert set(va.window_start_timestamps).issubset(val_ts_set)
    assert set(va.target_timestamps).issubset(val_ts_set)
    assert set(te.window_start_timestamps).issubset(test_ts_set)
    assert set(te.target_timestamps).issubset(test_ts_set)


def test_leakage_scaler_and_profiles_invariant_to_val_test_mutations() -> None:
    """Leakage checks 5, 6, 7 & 8: Scaler, train arrays, and profiles ignore val/test edits."""
    raw_base = _make_contiguous_synthetic(n_hours=150, val_offset=0.0, test_offset=0.0)
    raw_mutated = _make_contiguous_synthetic(n_hours=150, val_offset=50000.0, test_offset=90000.0)

    clean_base, _ = clean_and_consolidate_traffic(raw_base)
    clean_mut, _ = clean_and_consolidate_traffic(raw_mutated)

    sp_base = split_chronologically(clean_base)
    sp_mut = split_chronologically(clean_mut)

    sc_base = TrafficVolumeScaler.fit(sp_base.train, source_dataset_sha256="syn")
    sc_mut = TrafficVolumeScaler.fit(sp_mut.train, source_dataset_sha256="syn")

    # Scaler depends strictly on unique training observations
    expected_mean = float(np.mean(sp_base.train["traffic_volume"].to_numpy(dtype=np.float64)))
    expected_std = float(np.std(sp_base.train["traffic_volume"].to_numpy(dtype=np.float64), ddof=0))
    assert sc_base.training_mean == expected_mean
    assert sc_base.training_std == expected_std
    assert sc_base.training_mean == sc_mut.training_mean
    assert sc_base.training_std == sc_mut.training_std

    # Prepared training arrays are bit-for-bit identical despite huge val/test shifts
    tr_base = build_sliding_windows(sp_base.train, scaler=sc_base, sequence_length=24, horizon=1)
    tr_mut = build_sliding_windows(sp_mut.train, scaler=sc_mut, sequence_length=24, horizon=1)
    assert np.array_equal(tr_base.X, tr_mut.X)
    assert np.array_equal(tr_base.y, tr_mut.y)
    assert np.array_equal(tr_base.y_raw, tr_mut.y_raw)

    # Historical profiles depend solely on training data
    prof_base = compute_historical_profiles(sp_base.train, source_dataset_sha256="syn")
    prof_mut = compute_historical_profiles(sp_mut.train, source_dataset_sha256="syn")
    assert prof_base == prof_mut


def test_leakage_absent_hours_never_imputed_and_targets_are_genuine() -> None:
    """Leakage checks 9 & 10: Absent hours block spanning windows; targets equal measured data."""
    # Drop hour index 30 inside the training partition
    raw = _make_contiguous_synthetic(n_hours=150, drop_hour_idx=30)
    cleaned, _ = clean_and_consolidate_traffic(raw)
    dropped_ts = np.datetime64("2021-01-02T06:00:00")
    assert dropped_ts not in set(cleaned["date_time"].to_numpy(dtype="datetime64[s]"))

    splits = split_chronologically(cleaned)
    scaler = TrafficVolumeScaler.fit(splits.train, source_dataset_sha256="syn")
    tr = build_sliding_windows(splits.train, scaler=scaler, sequence_length=24, horizon=1)

    # No window may span across the dropped timestamp
    for i in range(len(tr.target_timestamps)):
        assert not (tr.window_start_timestamps[i] <= dropped_ts <= tr.target_timestamps[i])

    # Every evaluation target matches actual measured traffic_volume at that timestamp
    va = build_sliding_windows(splits.validation, scaler=scaler, sequence_length=24, horizon=1)
    te = build_sliding_windows(splits.test, scaler=scaler, sequence_length=24, horizon=1)
    lookup = dict(
        zip(
            cleaned["date_time"].to_numpy(dtype="datetime64[s]"),
            cleaned["traffic_volume"].to_numpy(dtype=np.float32),
            strict=True,
        )
    )
    for arr in (tr, va, te):
        for ts_val, y_raw_val in zip(arr.target_timestamps, arr.y_raw[:, 0], strict=True):
            assert y_raw_val == lookup[ts_val]
