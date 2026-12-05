"""Deterministic data cleaning, timestamp consolidation, and segment labeling."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficguard.data.schema import TIMESTAMP_COLUMN, load_raw_csv, validate_schema

logger = logging.getLogger(__name__)


def _resolve_holiday_label(labels: list[str]) -> tuple[str, bool]:
    """Resolve holiday labels deterministically across repeated-timestamp rows.

    Returns:
        resolved_label: Single deterministic holiday string.
        had_discrepancy: True if more than one distinct holiday label existed.
    """
    unique_labels = sorted({str(lbl).strip() for lbl in labels})
    if len(unique_labels) == 1:
        return unique_labels[0], False
    non_none = [lbl for lbl in unique_labels if lbl != "None" and lbl != ""]
    if non_none:
        return non_none[0], True
    return "None", True


def assign_continuous_segments(timestamps: pd.Series) -> pd.Series:
    """Assign 1-based segment IDs incremented whenever consecutive timestamps != 1 hour."""
    ts = pd.to_datetime(timestamps)
    is_new_segment = ts.diff().ne(pd.Timedelta(hours=1)).fillna(True)
    return is_new_segment.cumsum().astype("int64")


def clean_and_consolidate_traffic(
    raw_df: pd.DataFrame,
    interim_output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Metro Interstate Traffic Volume observations without synthetic imputation.

    Steps:
    1. Validate required schema and parse timestamps / numeric traffic_volume.
    2. Remove exact duplicate rows.
    3. Group by timestamp, verify traffic_volume agreement, and exclude conflicts.
    4. Resolve any holiday label discrepancies deterministically and report them.
    5. Sort chronologically, verify timestamp uniqueness, and assign segment_id.
    """
    schema_report = validate_schema(raw_df, raise_on_structural_error=True)

    work = raw_df.copy()
    raw_row_count = int(len(work))

    work["_parsed_ts"] = pd.to_datetime(work[TIMESTAMP_COLUMN], errors="coerce")
    work["_traffic_num"] = pd.to_numeric(work["traffic_volume"], errors="coerce")
    work["_holiday_clean"] = work["holiday"].astype(str).str.strip()

    invalid_ts_rows = int(work["_parsed_ts"].isna().sum())
    invalid_target_rows = int(
        (work["_traffic_num"].isna() | ~np.isfinite(work["_traffic_num"]) | (work["_traffic_num"] < 0)).sum()
    )

    valid_mask = (
        work["_parsed_ts"].notna()
        & work["_traffic_num"].notna()
        & np.isfinite(work["_traffic_num"])
        & (work["_traffic_num"] >= 0)
    )
    valid_df = work.loc[valid_mask].copy()
    excluded_invalid_rows = raw_row_count - int(len(valid_df))

    # Step 4: Remove exact duplicate rows on original schema columns
    exact_dup_removed = int(valid_df.duplicated(subset=list(raw_df.columns), keep="first").sum())
    dedup_df = valid_df.drop_duplicates(subset=list(raw_df.columns), keep="first").copy()

    # Steps 5-8: Group by timestamp and verify traffic_volume agreement
    ts_counts = dedup_df["_parsed_ts"].value_counts()
    repeated_ts = ts_counts[ts_counts > 1].index
    repeated_groups_after_exact_dedup = int(len(repeated_ts))

    conflicting_timestamps: list[pd.Timestamp] = []
    holiday_discrepancies: list[dict[str, Any]] = []
    consolidated_rows: list[dict[str, Any]] = []

    # Fast vectorized path for unique timestamps
    unique_mask = ~dedup_df["_parsed_ts"].isin(repeated_ts)
    unique_part = dedup_df.loc[unique_mask]
    consolidated_frames: list[pd.DataFrame] = []
    if not unique_part.empty:
        consolidated_frames.append(
            pd.DataFrame(
                {
                    "date_time": unique_part["_parsed_ts"].to_numpy(),
                    "traffic_volume": unique_part["_traffic_num"].to_numpy(dtype=np.float64),
                    "holiday": unique_part["_holiday_clean"].to_numpy(),
                    "is_holiday": np.where(
                        unique_part["_holiday_clean"].to_numpy() == "None", 0, 1
                    ).astype(np.int64),
                }
            )
        )

    # Group inspection for repeated timestamps
    if repeated_groups_after_exact_dedup > 0:
        rep_df = dedup_df.loc[~unique_mask]
        for ts, grp in rep_df.groupby("_parsed_ts", sort=True):
            distinct_tv = grp["_traffic_num"].unique()
            if len(distinct_tv) > 1:
                conflicting_timestamps.append(ts)
                logger.warning(
                    "Excluding conflicting traffic_volume at %s: %s",
                    ts.isoformat(),
                    distinct_tv.tolist(),
                )
                continue

            resolved_hol, hol_diff = _resolve_holiday_label(grp["_holiday_clean"].tolist())
            if hol_diff:
                holiday_discrepancies.append(
                    {
                        "timestamp": ts.isoformat(),
                        "labels_seen": sorted(grp["_holiday_clean"].unique().tolist()),
                        "resolved_label": resolved_hol,
                    }
                )
            consolidated_rows.append(
                {
                    "date_time": ts,
                    "traffic_volume": float(distinct_tv[0]),
                    "holiday": resolved_hol,
                    "is_holiday": 0 if resolved_hol == "None" else 1,
                }
            )

    if consolidated_rows:
        consolidated_frames.append(pd.DataFrame(consolidated_rows))

    if not consolidated_frames:
        raise ValueError("No valid records remained after cleaning and timestamp consolidation.")

    cleaned = pd.concat(consolidated_frames, ignore_index=True)

    cleaned = cleaned.sort_values("date_time", kind="mergesort").reset_index(drop=True)
    if not cleaned["date_time"].is_unique:
        raise AssertionError("Timestamp uniqueness invariant violated after consolidation.")

    cleaned["segment_id"] = assign_continuous_segments(cleaned["date_time"])

    holiday_hours = {
        int(h): int(c)
        for h, c in cleaned.loc[cleaned["is_holiday"] == 1, "date_time"].dt.hour.value_counts().sort_index().items()
    }

    if interim_output_path is not None:
        out_path = Path(interim_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_df = cleaned.copy()
        export_df["date_time"] = export_df["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
        export_df["traffic_volume"] = export_df["traffic_volume"].astype("float64")
        export_df.to_csv(out_path, index=False)
        logger.info("Saved cleaned analytical dataset to %s (%d rows)", out_path, len(export_df))

    report: dict[str, Any] = {
        "schema_structurally_valid": schema_report.is_structurally_valid,
        "raw_row_count": raw_row_count,
        "invalid_timestamp_rows": invalid_ts_rows,
        "invalid_traffic_target_rows": invalid_target_rows,
        "excluded_invalid_rows": excluded_invalid_rows,
        "exact_duplicate_rows_removed": exact_dup_removed,
        "repeated_timestamp_groups_after_exact_dedup": repeated_groups_after_exact_dedup,
        "conflicting_timestamp_groups_excluded": len(conflicting_timestamps),
        "conflicting_timestamps": [ts.isoformat() for ts in conflicting_timestamps],
        "holiday_discrepancies_resolved": holiday_discrepancies,
        "final_unique_timestamps": int(len(cleaned)),
        "zero_traffic_observations_retained": int((cleaned["traffic_volume"] == 0).sum()),
        "continuous_segment_count": int(cleaned["segment_id"].nunique()),
        "earliest_timestamp": cleaned["date_time"].iloc[0].isoformat(),
        "latest_timestamp": cleaned["date_time"].iloc[-1].isoformat(),
        "holiday_observation_count": int((cleaned["is_holiday"] == 1).sum()),
        "holiday_hour_distribution": holiday_hours,
        "cleaned_columns": list(cleaned.columns),
    }
    return cleaned, report


def load_and_clean_dataset(
    raw_dataset_path: str | Path,
    interim_output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the compressed raw CSV preserving 'None' holidays and run deterministic cleaning."""
    raw_df = load_raw_csv(raw_dataset_path)
    return clean_and_consolidate_traffic(raw_df, interim_output_path=interim_output_path)
