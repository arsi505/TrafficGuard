"""Leakage-free sliding-window sequence construction and NPZ serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from trafficguard.data.features import STANDARD_FEATURE_ORDER, build_standard_feature_matrix
from trafficguard.data.scaling import TrafficVolumeScaler


@dataclass(frozen=True)
class PreparedPartitionArrays:
    """Model-ready arrays and temporal metadata for one chronological partition."""

    X: np.ndarray
    y: np.ndarray
    y_raw: np.ndarray
    traffic_raw: np.ndarray
    target_timestamps: np.ndarray
    window_start_timestamps: np.ndarray
    window_end_timestamps: np.ndarray


def build_sliding_windows(
    partition_df: pd.DataFrame,
    scaler: TrafficVolumeScaler,
    sequence_length: int = 24,
    horizon: int = 1,
    feature_order: tuple[str, ...] | list[str] = STANDARD_FEATURE_ORDER,
) -> PreparedPartitionArrays:
    """Build contiguous sliding windows strictly inside a single chronological partition.

    For each valid target timestamp ``t``, the input window spans ``[t - L, ..., t - 1]``
    when ``horizon == 1``, and ``[t - H - L + 1, ..., t - H]`` in general, requiring all
    ``L`` historical timestamps and target ``t`` to belong to the same contiguous
    1-hour segment (`segment_id`) with exact 1-hour spacing.
    """
    if sequence_length < 1 or horizon < 1:
        raise ValueError("sequence_length and horizon must be >= 1.")

    df = partition_df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time", kind="mergesort").reset_index(drop=True)

    raw_traffic = pd.to_numeric(df["traffic_volume"], errors="raise").to_numpy(dtype=np.float32)
    scaled_traffic = np.asarray(scaler.transform(raw_traffic), dtype=np.float32)
    feature_matrix = build_standard_feature_matrix(
        df=df,
        scaled_traffic_volume=scaled_traffic,
        expected_feature_order=feature_order,
    )

    ts_np = df["date_time"].to_numpy(dtype="datetime64[s]")
    seg_ids = df["segment_id"].to_numpy(dtype=np.int64)
    n = len(df)

    # Identify contiguous runs within the partition where consecutive timestamps differ by 3600s
    step_sec = np.diff(ts_np.astype("int64"))
    same_seg = seg_ids[1:] == seg_ids[:-1]
    is_contiguous_step = (step_sec == 3600) & same_seg

    # run_length[i] = number of consecutive hourly steps ending at index i (1-based)
    run_length = np.ones(n, dtype=np.int64)
    for idx in range(1, n):
        if is_contiguous_step[idx - 1]:
            run_length[idx] = run_length[idx - 1] + 1

    required_contiguous = sequence_length + horizon
    valid_target_indices = np.flatnonzero(run_length >= required_contiguous)

    num_samples = len(valid_target_indices)
    num_features = feature_matrix.shape[1]

    if num_samples == 0:
        return PreparedPartitionArrays(
            X=np.empty((0, sequence_length, num_features), dtype=np.float32),
            y=np.empty((0, 1), dtype=np.float32),
            y_raw=np.empty((0, 1), dtype=np.float32),
            traffic_raw=np.empty((0, sequence_length), dtype=np.float32),
            target_timestamps=np.empty((0,), dtype="datetime64[s]"),
            window_start_timestamps=np.empty((0,), dtype="datetime64[s]"),
            window_end_timestamps=np.empty((0,), dtype="datetime64[s]"),
        )

    X = np.empty((num_samples, sequence_length, num_features), dtype=np.float32)
    traffic_hist_raw = np.empty((num_samples, sequence_length), dtype=np.float32)
    y = np.empty((num_samples, 1), dtype=np.float32)
    y_raw = np.empty((num_samples, 1), dtype=np.float32)
    target_ts = np.empty((num_samples,), dtype="datetime64[s]")
    start_ts = np.empty((num_samples,), dtype="datetime64[s]")
    end_ts = np.empty((num_samples,), dtype="datetime64[s]")

    for sample_idx, target_idx in enumerate(valid_target_indices):
        end_exclusive = target_idx - horizon + 1
        start_inclusive = end_exclusive - sequence_length
        X[sample_idx] = feature_matrix[start_inclusive:end_exclusive]
        traffic_hist_raw[sample_idx] = raw_traffic[start_inclusive:end_exclusive]
        y[sample_idx, 0] = scaled_traffic[target_idx]
        y_raw[sample_idx, 0] = raw_traffic[target_idx]
        target_ts[sample_idx] = ts_np[target_idx]
        start_ts[sample_idx] = ts_np[start_inclusive]
        end_ts[sample_idx] = ts_np[end_exclusive - 1]

    return PreparedPartitionArrays(
        X=X,
        y=y,
        y_raw=y_raw,
        traffic_raw=traffic_hist_raw,
        target_timestamps=target_ts,
        window_start_timestamps=start_ts,
        window_end_timestamps=end_ts,
    )


def save_partition_npz(arrays: PreparedPartitionArrays, output_path: str | Path) -> Path:
    """Serialize prepared partition arrays to compressed NPZ without Python objects."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        X=arrays.X,
        y=arrays.y,
        y_raw=arrays.y_raw,
        traffic_raw=arrays.traffic_raw,
        target_timestamps=arrays.target_timestamps,
        window_start_timestamps=arrays.window_start_timestamps,
        window_end_timestamps=arrays.window_end_timestamps,
    )
    return out
