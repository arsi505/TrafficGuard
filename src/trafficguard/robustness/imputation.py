"""Safe traffic corruption and strictly causal forward-fill + seasonal fallback imputation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class HistoricalFallbackLookup:
    """Fast O(1) lookup wrapper over frozen training-only historical_profiles.json."""

    def __init__(self, profiles: dict[str, Any]) -> None:
        self.profiles = profiles
        self.global_mean = float(profiles["global"]["mean"])

        self.hourly_mean = np.full(24, self.global_mean, dtype=np.float32)
        self.hourly_valid = np.zeros(24, dtype=bool)
        for hr_str, entry in profiles.get("by_hour", {}).items():
            hr = int(hr_str)
            if 0 <= hr < 24 and int(entry.get("count", 0)) > 0:
                self.hourly_mean[hr] = float(entry["mean"])
                self.hourly_valid[hr] = True

        self.weekday_hour_mean = np.full((7, 24), np.nan, dtype=np.float32)
        self.weekday_hour_valid = np.zeros((7, 24), dtype=bool)
        for entry in profiles.get("by_weekday_and_hour", {}).values():
            wd = int(entry["weekday"])
            hr = int(entry["hour"])
            if 0 <= wd < 7 and 0 <= hr < 24 and int(entry.get("count", 0)) > 0:
                self.weekday_hour_mean[wd, hr] = float(entry["mean"])
                self.weekday_hour_valid[wd, hr] = True

    @classmethod
    def from_json(cls, path: str | Path) -> HistoricalFallbackLookup:
        """Load frozen historical profiles from disk without refitting."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload)

    def lookup(self, weekday: int, hour: int) -> float:
        """Resolve fallback mean following weekday+hour -> hour -> global hierarchy."""
        if 0 <= weekday < 7 and 0 <= hour < 24 and self.weekday_hour_valid[weekday, hour]:
            return float(self.weekday_hour_mean[weekday, hour])
        if 0 <= hour < 24 and self.hourly_valid[hour]:
            return float(self.hourly_mean[hour])
        return self.global_mean

    def precompute_window_fallbacks(
        self,
        window_start_timestamps: np.ndarray,
        sequence_length: int = 24,
    ) -> np.ndarray:
        """Vectorized precomputation of (N, L) fallback matrix from window start timestamps."""
        n = len(window_start_timestamps)
        if n == 0:
            return np.empty((0, sequence_length), dtype=np.float32)

        offsets = np.arange(sequence_length, dtype="timedelta64[h]")
        grid_ts = window_start_timestamps[:, None].astype("datetime64[h]") + offsets[None, :]
        dt_index = pd.DatetimeIndex(grid_ts.ravel())
        weekdays = dt_index.day_of_week.to_numpy(dtype=np.int64)
        hours = dt_index.hour.to_numpy(dtype=np.int64)

        vals = np.full(len(weekdays), self.global_mean, dtype=np.float32)
        hr_mask = self.hourly_valid[hours]
        vals[hr_mask] = self.hourly_mean[hours[hr_mask]]
        wh_mask = self.weekday_hour_valid[weekdays, hours]
        vals[wh_mask] = self.weekday_hour_mean[weekdays[wh_mask], hours[wh_mask]]
        return vals.reshape(n, sequence_length)


def corrupt_traffic_sequence(
    traffic_raw: np.ndarray,
    observation_mask: np.ndarray,
) -> np.ndarray:
    """Create a fresh corrupted float32 traffic sequence with NaN at missing slots."""
    raw = np.asarray(traffic_raw, dtype=np.float32)
    mask = np.asarray(observation_mask, dtype=np.uint8)
    if raw.shape != mask.shape:
        raise ValueError(f"Shape mismatch: traffic_raw {raw.shape} vs mask {mask.shape}.")
    corrupted = np.where(mask == 1, raw, np.float32(np.nan)).astype(np.float32)
    return corrupted


def causal_impute_with_precomputed_fallback(
    corrupted_traffic: np.ndarray,
    observation_mask: np.ndarray,
    fallback_values: np.ndarray,
) -> np.ndarray:
    """Causally forward-fill missing values, using precomputed seasonal fallbacks at leading gaps.

    Never treats imputed values as genuine observations and never peeks into future indices.
    """
    L = len(observation_mask)
    imputed = np.empty(L, dtype=np.float32)
    last_genuine: float | None = None

    for idx in range(L):
        if observation_mask[idx] == 1:
            val = float(corrupted_traffic[idx])
            if not np.isfinite(val):
                raise ValueError(
                    f"Available observation at index {idx} has non-finite value {val}."
                )
            imputed[idx] = val
            last_genuine = val
        elif last_genuine is not None:
            imputed[idx] = last_genuine
        else:
            imputed[idx] = float(fallback_values[idx])

    if not np.isfinite(imputed).all():
        raise ValueError("Imputed traffic sequence contains non-finite values.")
    return imputed


def causal_impute(
    corrupted_traffic: np.ndarray,
    observation_mask: np.ndarray,
    historical_timestamps: np.ndarray | pd.DatetimeIndex | list[pd.Timestamp],
    fallback_profiles: dict[str, Any] | HistoricalFallbackLookup,
) -> np.ndarray:
    """Public causal imputation interface accepting ONLY corrupted traffic, mask, timestamps, and profiles.

    Notice: hidden genuine values and prediction targets are intentionally NOT accepted.
    """
    corr = np.asarray(corrupted_traffic, dtype=np.float32)
    mask = np.asarray(observation_mask, dtype=np.uint8)
    ts_idx = pd.DatetimeIndex(historical_timestamps)
    if not (len(corr) == len(mask) == len(ts_idx)):
        raise ValueError(
            "Length mismatch among corrupted_traffic, observation_mask, and timestamps."
        )

    lookup = (
        fallback_profiles
        if isinstance(fallback_profiles, HistoricalFallbackLookup)
        else HistoricalFallbackLookup(fallback_profiles)
    )
    fallback_values = np.array(
        [lookup.lookup(int(ts.day_of_week), int(ts.hour)) for ts in ts_idx],
        dtype=np.float32,
    )
    return causal_impute_with_precomputed_fallback(corr, mask, fallback_values)
