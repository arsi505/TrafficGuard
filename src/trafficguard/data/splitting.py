"""Deterministic chronological partitioning for TrafficGuard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplits:
    """Container for non-overlapping chronological partitions and metadata."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    manifest: dict[str, Any]


def split_chronologically(
    cleaned_df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    manifest_output_path: str | Path | None = None,
) -> ChronologicalSplits:
    """Split sorted unique-timestamp observations chronologically without shuffling.

    Raises:
        ValueError: If ratios do not sum to 1.0, input is unsorted, or timestamps duplicate.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    df = cleaned_df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    if not df["date_time"].is_monotonic_increasing:
        raise ValueError("Input DataFrame must be sorted chronologically before splitting.")
    if not df["date_time"].is_unique:
        raise ValueError("Input DataFrame timestamps must be unique before splitting.")

    n = int(len(df))
    if n < 3:
        raise ValueError(f"Need at least 3 observations to form train/val/test splits; got {n}.")

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    # Strict temporal ordering guards
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological partitions are empty.")
    if not (
        train_df["date_time"].iloc[-1]
        < val_df["date_time"].iloc[0]
        <= val_df["date_time"].iloc[-1]
        < test_df["date_time"].iloc[0]
    ):
        raise AssertionError("Chronological boundary ordering violated across partitions.")

    manifest: dict[str, Any] = {
        "method": "chronological",
        "window_policy": "conservative_within_partition",
        "configured_ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "total_eligible_observations": n,
        "partitions": {
            "train": {
                "observation_count": int(len(train_df)),
                "actual_ratio": float(len(train_df) / n),
                "start_timestamp": train_df["date_time"].iloc[0].isoformat(),
                "end_timestamp": train_df["date_time"].iloc[-1].isoformat(),
            },
            "validation": {
                "observation_count": int(len(val_df)),
                "actual_ratio": float(len(val_df) / n),
                "start_timestamp": val_df["date_time"].iloc[0].isoformat(),
                "end_timestamp": val_df["date_time"].iloc[-1].isoformat(),
            },
            "test": {
                "observation_count": int(len(test_df)),
                "actual_ratio": float(len(test_df) / n),
                "start_timestamp": test_df["date_time"].iloc[0].isoformat(),
                "end_timestamp": test_df["date_time"].iloc[-1].isoformat(),
            },
        },
    }

    if manifest_output_path is not None:
        out = Path(manifest_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return ChronologicalSplits(
        train=train_df,
        validation=val_df,
        test=test_df,
        manifest=manifest,
    )
