"""Cached loading and exploratory slicing of TrafficGuard historical datasets."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.utils.config import load_config, resolve_project_path


@st.cache_data
def load_dataset_metadata(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Load D2 audit report, D3 split/preprocessing manifests, and attribution metadata."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])

    return {
        "raw_manifest": json.loads((raw_dir / "dataset_manifest.json").read_text(encoding="utf-8")),
        "data_audit": json.loads((metrics_dir / "data_audit.json").read_text(encoding="utf-8")),
        "preprocessing_summary": json.loads(
            (metrics_dir / "preprocessing_summary.json").read_text(encoding="utf-8")
        ),
        "preprocessing_manifest": json.loads(
            (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
        ),
        "split_manifest": json.loads(
            (processed_dir / "split_manifest.json").read_text(encoding="utf-8")
        ),
    }


@st.cache_data
def load_cleaned_hourly_series(config_path: str = "configs/default.yaml") -> pd.DataFrame:
    """Load consolidated hourly traffic series with explicit chronological split labels."""
    cfg = load_config(config_path)
    interim_path = resolve_project_path(cfg["paths"]["data_interim"]) / "traffic_cleaned.csv"
    split_manifest = load_dataset_metadata(config_path)["split_manifest"]

    df = pd.read_csv(interim_path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)
    df["hour"] = df["date_time"].dt.hour
    df["weekday_idx"] = df["date_time"].dt.day_of_week
    df["weekday"] = df["date_time"].dt.day_name()
    df["is_weekend"] = df["weekday_idx"] >= 5

    train_end = pd.Timestamp(split_manifest["partitions"]["train"]["end_timestamp"])
    val_end = pd.Timestamp(split_manifest["partitions"]["validation"]["end_timestamp"])
    df["partition"] = np.where(
        df["date_time"] <= train_end,
        "train",
        np.where(df["date_time"] <= val_end, "validation", "test"),
    )
    return df


def build_gap_preserving_series(
    df: pd.DataFrame,
    max_points: int | None = None,
) -> pd.DataFrame:
    """Insert NaN breaks wherever adjacent timestamps exceed 1 hour so plots never bridge gaps."""
    if df.empty:
        return df[["date_time", "traffic_volume", "partition"]].copy()

    sub = df[["date_time", "traffic_volume", "partition"]].copy()
    if max_points is not None and len(sub) > max_points:
        # Preserve contiguous chronological tail of selected slice rather than downsampling gaps.
        sub = sub.iloc[:max_points].copy()

    diffs = sub["date_time"].diff()
    gap_rows = sub.index[diffs > pd.Timedelta(hours=1)]
    if len(gap_rows) == 0:
        return sub

    break_records = []
    for idx in gap_rows:
        break_records.append(
            {
                "date_time": sub.loc[idx, "date_time"] - pd.Timedelta(minutes=1),
                "traffic_volume": np.nan,
                "partition": sub.loc[idx, "partition"],
            }
        )
    merged = (
        pd.concat([sub, pd.DataFrame(break_records)], ignore_index=True)
        .sort_values("date_time")
        .reset_index(drop=True)
    )
    return merged


@st.cache_data
def compute_temporal_gap_table(config_path: str = "configs/default.yaml") -> pd.DataFrame:
    """Compute actual temporal discontinuities (>1h gaps) across the consolidated timeline."""
    df = load_cleaned_hourly_series(config_path)
    ts = df["date_time"]
    diffs_h = ts.diff().dt.total_seconds().div(3600.0)
    gap_mask = diffs_h > 1.0
    gap_rows = []
    for idx in df.index[gap_mask]:
        gap_rows.append(
            {
                "gap_start_last_obs": ts.iloc[idx - 1],
                "gap_end_next_obs": ts.iloc[idx],
                "elapsed_hours": float(diffs_h.iloc[idx]),
                "missing_hourly_slots": int(round(diffs_h.iloc[idx] - 1.0)),
                "partition_at_resumption": str(df.iloc[idx]["partition"]),
            }
        )
    return pd.DataFrame(gap_rows)


@st.cache_resource
def load_prepared_partition_dataset(
    partition: str,
    config_path: str = "configs/default.yaml",
) -> TrafficGuardWindowDataset:
    """Load prepared (N, 24, 7) window dataset cleanly without copying or leakage."""
    if partition not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported partition {partition!r}.")
    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    seq_len = int(cfg["forecasting"]["sequence_length"])
    return TrafficGuardWindowDataset(
        processed_dir / f"{partition}.npz",
        expected_sequence_length=seq_len,
        expected_num_features=7,
    )


@st.cache_resource
def load_frozen_scaler_and_profiles(
    config_path: str = "configs/default.yaml",
) -> tuple[TrafficVolumeScaler, HistoricalFallbackLookup]:
    """Load training-only frozen Z-score scaler and weekday/hour historical profiles."""
    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
    return scaler, fallback


def get_partition_window_index_table(
    partition: str,
    config_path: str = "configs/default.yaml",
) -> pd.DataFrame:
    """Return lightweight metadata table indexing windows in a prepared partition."""
    ds = load_prepared_partition_dataset(partition=partition, config_path=config_path)
    ts = pd.to_datetime(ds.target_timestamps.astype(str))
    return pd.DataFrame(
        {
            "window_idx": np.arange(len(ds), dtype=np.int64),
            "sample_id": ds.sample_ids,
            "window_start": ds.window_start_timestamps.astype(str),
            "target_timestamp": ts,
            "target_label": ts.strftime("%Y-%m-%d %H:%M (%a)"),
            "y_raw": ds.y_raw.reshape(-1),
        }
    )


def get_window_sample_bundle(
    partition: str,
    window_idx: int,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Retrieve one genuine window's raw traffic, normalized features, timestamps, and target."""
    ds = load_prepared_partition_dataset(partition=partition, config_path=config_path)
    if window_idx < 0 or window_idx >= len(ds):
        raise IndexError(
            f"window_idx {window_idx} out of range [0, {len(ds) - 1}] for {partition}."
        )

    start_ts = pd.Timestamp(str(ds.window_start_timestamps[window_idx]))
    hist_timestamps = pd.date_range(start=start_ts, periods=int(ds.X.shape[1]), freq="1h")
    target_ts = pd.Timestamp(str(ds.target_timestamps[window_idx]))

    return {
        "partition": partition,
        "window_idx": int(window_idx),
        "sample_id": int(ds.sample_ids[window_idx]),
        "window_start_timestamp": start_ts,
        "historical_timestamps": hist_timestamps,
        "target_timestamp": target_ts,
        "clean_traffic_raw": ds.traffic_raw[window_idx].astype(np.float64, copy=True),
        "calendar_features": ds.X[window_idx, :, 1:].numpy().astype(np.float32, copy=True),
        "clean_model_input_v1": ds.X[window_idx].numpy().astype(np.float32, copy=True),
        "target_normalized": ds.y[window_idx].numpy().astype(np.float32, copy=True),
        "target_raw": float(ds.y_raw[window_idx, 0]),
    }
