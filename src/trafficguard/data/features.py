"""Deterministic calendar feature engineering for TrafficGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd

STANDARD_FEATURE_ORDER: tuple[str, ...] = (
    "traffic_volume",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "is_holiday",
)


def compute_calendar_features(
    timestamps: pd.Series,
    holiday_values: pd.Series,
) -> pd.DataFrame:
    """Compute the 6 deterministic calendar features in standard order.

    Note:
        `traffic_volume` is combined separately (scaled for model inputs, raw preserved
        for target/D4 history) so calendar encodings remain unscaled in [-1, 1] and {0, 1}.
    """
    ts = pd.to_datetime(timestamps)
    hours = ts.dt.hour.to_numpy(dtype=np.float64)
    weekdays = ts.dt.day_of_week.to_numpy(dtype=np.float64)  # Monday=0 .. Sunday=6

    hour_angle = 2.0 * np.pi * hours / 24.0
    weekday_angle = 2.0 * np.pi * weekdays / 7.0

    is_weekend = (weekdays >= 5.0).astype(np.float32)

    if pd.api.types.is_numeric_dtype(holiday_values):
        is_holiday = (holiday_values.to_numpy(dtype=np.float32) != 0.0).astype(np.float32)
    else:
        hol_str = holiday_values.astype(str).str.strip()
        is_holiday = (~hol_str.isin(["None", ""])).astype(np.float32)

    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour_angle).astype(np.float32),
            "hour_cos": np.cos(hour_angle).astype(np.float32),
            "weekday_sin": np.sin(weekday_angle).astype(np.float32),
            "weekday_cos": np.cos(weekday_angle).astype(np.float32),
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
        },
        index=timestamps.index,
    )


def build_standard_feature_matrix(
    df: pd.DataFrame,
    scaled_traffic_volume: np.ndarray,
    expected_feature_order: tuple[str, ...] | list[str] = STANDARD_FEATURE_ORDER,
) -> np.ndarray:
    """Assemble the (N, 7) float32 feature matrix in strict documented order."""
    if tuple(expected_feature_order) != STANDARD_FEATURE_ORDER:
        raise ValueError(
            f"Unexpected feature order {list(expected_feature_order)}; "
            f"expected {list(STANDARD_FEATURE_ORDER)}."
        )

    cal_df = compute_calendar_features(df["date_time"], df["holiday"])
    traffic_col = np.asarray(scaled_traffic_volume, dtype=np.float32).reshape(-1, 1)
    if len(traffic_col) != len(cal_df):
        raise ValueError("Length mismatch between traffic_volume and calendar DataFrame.")

    matrix = np.column_stack(
        [
            traffic_col,
            cal_df["hour_sin"].to_numpy(dtype=np.float32),
            cal_df["hour_cos"].to_numpy(dtype=np.float32),
            cal_df["weekday_sin"].to_numpy(dtype=np.float32),
            cal_df["weekday_cos"].to_numpy(dtype=np.float32),
            cal_df["is_weekend"].to_numpy(dtype=np.float32),
            cal_df["is_holiday"].to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32, copy=False)
    return matrix
