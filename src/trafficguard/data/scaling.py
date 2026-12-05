"""Training-only traffic volume standardization and historical fallback profiles."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficguard.data.features import STANDARD_FEATURE_ORDER

WEEKDAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


@dataclass(frozen=True)
class TrafficVolumeScaler:
    """Z-score scaler fitted exclusively on unique training-partition traffic observations."""

    method: str
    training_mean: float
    training_std: float
    std_ddof: int
    training_observation_count: int
    training_start_timestamp: str
    training_end_timestamp: str
    source_dataset_sha256: str
    feature_names: list[str]
    scaled_feature: str
    config_version: str

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        source_dataset_sha256: str,
        config_version: str = "D3",
    ) -> TrafficVolumeScaler:
        """Fit mean and population std (ddof=0) strictly on training-partition values."""
        if train_df.empty:
            raise ValueError("Cannot fit TrafficVolumeScaler on an empty training DataFrame.")

        values = pd.to_numeric(train_df["traffic_volume"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError("Training traffic_volume contains NaN or non-finite values.")

        ts = pd.to_datetime(train_df["date_time"])
        if not ts.is_unique:
            raise ValueError("Training observations must have unique timestamps when fitting scaler.")

        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=0))
        if not np.isfinite(mean_val) or not np.isfinite(std_val) or std_val <= 0.0:
            raise ValueError(
                f"Invalid training scaler statistics: mean={mean_val}, std={std_val}."
            )

        return cls(
            method="z_score_standardization",
            training_mean=mean_val,
            training_std=std_val,
            std_ddof=0,
            training_observation_count=int(len(values)),
            training_start_timestamp=ts.min().isoformat(),
            training_end_timestamp=ts.max().isoformat(),
            source_dataset_sha256=source_dataset_sha256,
            feature_names=list(STANDARD_FEATURE_ORDER),
            scaled_feature="traffic_volume",
            config_version=config_version,
        )

    def transform(self, values: np.ndarray | pd.Series | float) -> np.ndarray | float:
        """Standardize traffic volume values using frozen training statistics."""
        if np.isscalar(values):
            return float((float(values) - self.training_mean) / self.training_std)
        arr = np.asarray(values, dtype=np.float64)
        return ((arr - self.training_mean) / self.training_std).astype(np.float32)

    def inverse_transform(self, values: np.ndarray | pd.Series | float) -> np.ndarray | float:
        """Restore original vehicles-per-hour scale using frozen training statistics."""
        if np.isscalar(values):
            return float(float(values) * self.training_std + self.training_mean)
        arr = np.asarray(values, dtype=np.float64)
        return (arr * self.training_std + self.training_mean).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler state to a JSON-compatible dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Persist fitted scaler state without pickle."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TrafficVolumeScaler:
        """Load a previously fitted scaler from JSON without refitting."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        scaler = cls(**payload)
        if (
            not np.isfinite(scaler.training_mean)
            or not np.isfinite(scaler.training_std)
            or scaler.training_std <= 0.0
        ):
            raise ValueError("Loaded scaler contains invalid mean or non-positive std.")
        return scaler


def compute_historical_profiles(
    train_df: pd.DataFrame,
    source_dataset_sha256: str,
) -> dict[str, Any]:
    """Compute descriptive training-only historical traffic profiles for D4 causal fallbacks."""
    if train_df.empty:
        raise ValueError("Cannot compute historical profiles on empty training DataFrame.")

    work = train_df.copy()
    work["date_time"] = pd.to_datetime(work["date_time"])
    work["traffic_volume"] = pd.to_numeric(work["traffic_volume"], errors="coerce")
    if work["traffic_volume"].isna().any() or not np.isfinite(work["traffic_volume"]).all():
        raise ValueError("Training traffic_volume contains NaN or non-finite values.")

    work["hour"] = work["date_time"].dt.hour
    work["weekday"] = work["date_time"].dt.day_of_week

    global_mean = float(work["traffic_volume"].mean())
    global_count = int(len(work))

    hourly_grp = work.groupby("hour")["traffic_volume"].agg(["mean", "count"])
    hourly_profiles = {
        str(int(h)): {"mean": float(row["mean"]), "count": int(row["count"])}
        for h, row in hourly_grp.iterrows()
    }

    wh_grp = work.groupby(["weekday", "hour"])["traffic_volume"].agg(["mean", "count"])
    weekday_hour_profiles: dict[str, dict[str, Any]] = {}
    for (wd, hr), row in wh_grp.iterrows():
        key = f"{int(wd)}_{int(hr)}"
        weekday_hour_profiles[key] = {
            "weekday": int(wd),
            "weekday_name": WEEKDAY_NAMES[int(wd)],
            "hour": int(hr),
            "mean": float(row["mean"]),
            "count": int(row["count"]),
        }

    return {
        "fit_partition": "train",
        "source_dataset_sha256": source_dataset_sha256,
        "training_start_timestamp": work["date_time"].min().isoformat(),
        "training_end_timestamp": work["date_time"].max().isoformat(),
        "fallback_hierarchy": [
            "weekday_and_hour_average",
            "hour_of_day_average",
            "global_training_mean",
        ],
        "global": {
            "mean": global_mean,
            "count": global_count,
        },
        "by_hour": hourly_profiles,
        "by_weekday_and_hour": weekday_hour_profiles,
    }


def save_historical_profiles(profiles: dict[str, Any], path: str | Path) -> Path:
    """Persist training-only historical profiles to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    return out_path
