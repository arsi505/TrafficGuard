"""Independent dataset audit, continuity analysis, and forecasting feasibility assessment."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficguard.data.download import compute_sha256
from trafficguard.data.schema import (
    EXPECTED_COLUMNS,
    NUMERIC_COLUMNS,
    TIMESTAMP_COLUMN,
    load_raw_csv,
    validate_schema,
)
from trafficguard.utils.config import load_config, resolve_project_path

logger = logging.getLogger(__name__)

CANDIDATE_WINDOW_LENGTHS: tuple[int, ...] = (12, 24, 48, 72)


def _compute_traffic_stats(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive summary statistics for a finite traffic volume series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[np.isfinite(clean)]
    n = int(len(clean))
    if n == 0:
        return {"count": 0}

    zero_count = int((clean == 0).sum())
    pct_points = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    pct_values = np.percentile(clean.to_numpy(dtype=np.float64), pct_points)
    percentiles = {f"p{p}": float(val) for p, val in zip(pct_points, pct_values, strict=True)}

    return {
        "count": n,
        "min": float(clean.min()),
        "max": float(clean.max()),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std(ddof=1)) if n > 1 else 0.0,
        "q1": percentiles["p25"],
        "q3": percentiles["p75"],
        "iqr": percentiles["p75"] - percentiles["p25"],
        "percentiles": percentiles,
        "zero_count": zero_count,
        "zero_pct": float(zero_count / n * 100.0),
    }


def consolidate_unique_timestamps(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Consolidate repeated timestamps only when traffic_volume agrees; exclude conflicts.

    Returns:
        consolidated_df: Sorted DataFrame with unique valid timestamps and agreeing targets.
        duplicate_report: Detailed breakdown of exact duplicates, repeated timestamp groups,
            agreeing vs. conflicting targets, and weather differences.
    """
    work = df.copy()
    work["_parsed_ts"] = pd.to_datetime(work[TIMESTAMP_COLUMN], errors="coerce")
    work["_traffic_num"] = pd.to_numeric(work["traffic_volume"], errors="coerce")

    exact_dup_excess = int(df.duplicated(keep="first").sum())
    exact_dup_total_rows = int(df.duplicated(keep=False).sum())

    valid_ts_df = work.dropna(subset=["_parsed_ts"]).copy()
    unique_valid_ts_count = int(valid_ts_df["_parsed_ts"].nunique())

    ts_counts = valid_ts_df["_parsed_ts"].value_counts()
    repeated_ts_index = ts_counts[ts_counts > 1].index
    repeated_group_count = int(len(repeated_ts_index))
    repeated_row_count = int(valid_ts_df["_parsed_ts"].isin(repeated_ts_index).sum())

    agreeing_groups = 0
    conflicting_groups = 0
    agreeing_diff_weather_groups = 0
    weather_diff_by_col: dict[str, int] = {
        "holiday": 0,
        "temp": 0,
        "rain_1h": 0,
        "snow_1h": 0,
        "clouds_all": 0,
        "weather_main": 0,
        "weather_description": 0,
    }
    conflicting_examples: list[dict[str, Any]] = []
    conflicting_timestamps: set[pd.Timestamp] = set()

    if repeated_group_count > 0:
        rep_df = valid_ts_df[valid_ts_df["_parsed_ts"].isin(repeated_ts_index)]
        for ts, grp in rep_df.groupby("_parsed_ts", sort=True):
            unique_targets = grp["_traffic_num"].dropna().unique()
            has_na_target = bool(grp["_traffic_num"].isna().any())
            diff_cols: list[str] = []
            for col in weather_diff_by_col:
                if grp[col].nunique(dropna=False) > 1:
                    weather_diff_by_col[col] += 1
                    diff_cols.append(col)

            if len(unique_targets) == 1 and not has_na_target:
                agreeing_groups += 1
                if diff_cols:
                    agreeing_diff_weather_groups += 1
            else:
                conflicting_groups += 1
                conflicting_timestamps.add(ts)
                conflicting_examples.append(
                    {
                        "timestamp": ts.isoformat(),
                        "row_count": int(len(grp)),
                        "traffic_volumes": [
                            None if pd.isna(v) else float(v) for v in grp["_traffic_num"].tolist()
                        ],
                        "weather_mains": grp["weather_main"].astype(str).tolist(),
                    }
                )

    # Filter to valid timestamps, valid finite non-negative targets, and non-conflicting timestamps
    eligible = valid_ts_df[
        ~valid_ts_df["_parsed_ts"].isin(conflicting_timestamps)
        & valid_ts_df["_traffic_num"].notna()
        & np.isfinite(valid_ts_df["_traffic_num"])
        & (valid_ts_df["_traffic_num"] >= 0)
    ].copy()
    eligible = eligible.sort_values("_parsed_ts", kind="mergesort")
    consolidated = eligible.drop_duplicates(subset=["_parsed_ts"], keep="first").reset_index(
        drop=True
    )

    duplicate_report = {
        "exact_duplicate_excess_rows": exact_dup_excess,
        "exact_duplicate_involved_rows": exact_dup_total_rows,
        "unique_valid_timestamps": unique_valid_ts_count,
        "repeated_timestamp_groups": repeated_group_count,
        "repeated_timestamp_rows": repeated_row_count,
        "agreeing_traffic_groups": agreeing_groups,
        "conflicting_traffic_groups": conflicting_groups,
        "conflicting_timestamp_rows": int(
            valid_ts_df["_parsed_ts"].isin(conflicting_timestamps).sum()
        ),
        "agreeing_with_weather_differences_groups": agreeing_diff_weather_groups,
        "weather_differences_among_repeated_groups": weather_diff_by_col,
        "conflicting_timestamp_examples": conflicting_examples,
        "consolidated_eligible_unique_timestamps": int(len(consolidated)),
    }
    return consolidated, duplicate_report


def analyze_temporal_continuity(
    timestamps: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Analyze hourly grid continuity, missing gaps, and contiguous segments."""
    ts_sorted = pd.Series(pd.to_datetime(timestamps)).dropna().drop_duplicates().sort_values()
    ts_sorted = ts_sorted.reset_index(drop=True)
    if ts_sorted.empty:
        raise ValueError("Cannot analyze temporal continuity on empty timestamp series.")

    min_ts = ts_sorted.iloc[0]
    max_ts = ts_sorted.iloc[-1]
    nominal_grid = pd.date_range(start=min_ts, end=max_ts, freq="1h")
    expected_hours = int(len(nominal_grid))

    off_hour_count = int(((ts_sorted.dt.minute != 0) | (ts_sorted.dt.second != 0)).sum())
    observed_set = set(ts_sorted)
    absent_grid = nominal_grid[~nominal_grid.isin(observed_set)]
    absent_hours = int(len(absent_grid))
    missing_hour_pct = float(absent_hours / expected_hours * 100.0) if expected_hours > 0 else 0.0

    diffs_hours = ts_sorted.diff().dropna().dt.total_seconds() / 3600.0
    intervals_gt_1h = int((diffs_hours > 1.0).sum())
    intervals_eq_1h = int((diffs_hours == 1.0).sum())
    intervals_lt_1h = int((diffs_hours < 1.0).sum())

    # Identify contiguous observation segments (1-hour steps)
    is_new_seg = ts_sorted.diff().ne(pd.Timedelta(hours=1)).fillna(True)
    seg_ids = is_new_seg.cumsum()
    seg_df = (
        pd.DataFrame({"timestamp": ts_sorted, "segment_id": seg_ids})
        .groupby("segment_id")
        .agg(
            start_timestamp=("timestamp", "min"),
            end_timestamp=("timestamp", "max"),
            length_hours=("timestamp", "count"),
        )
        .reset_index(drop=True)
    )

    # Identify contiguous missing periods (where consecutive observed gap > 1 hour)
    gap_rows: list[dict[str, Any]] = []
    for idx in range(1, len(ts_sorted)):
        prev_ts = ts_sorted.iloc[idx - 1]
        curr_ts = ts_sorted.iloc[idx]
        delta_h = (curr_ts - prev_ts).total_seconds() / 3600.0
        if delta_h > 1.0:
            missing_h = delta_h - 1.0
            gap_rows.append(
                {
                    "last_observed_timestamp": prev_ts.isoformat(),
                    "next_observed_timestamp": curr_ts.isoformat(),
                    "interval_hours": float(delta_h),
                    "missing_hours": float(missing_h),
                    "gap_start_expected": (prev_ts + pd.Timedelta(hours=1)).isoformat(),
                    "gap_end_expected": (curr_ts - pd.Timedelta(hours=1)).isoformat(),
                }
            )
    gap_df = pd.DataFrame(gap_rows)

    if not gap_df.empty:
        mh = gap_df["missing_hours"]
        bins = [0, 1, 3, 6, 12, 24, 72, float("inf")]
        labels = ["1h", "2-3h", "4-6h", "7-12h", "13-24h", "25-72h", ">72h"]
        bucket_counts = pd.cut(mh, bins=bins, labels=labels, right=True).value_counts()
        gap_distribution = {str(lbl): int(bucket_counts.get(lbl, 0)) for lbl in labels}
        gap_stats: dict[str, Any] = {
            "missing_period_count": int(len(gap_df)),
            "total_missing_hours_from_gaps": float(mh.sum()),
            "min_missing_hours": float(mh.min()),
            "max_missing_hours": float(mh.max()),
            "median_missing_hours": float(mh.median()),
            "mean_missing_hours": float(mh.mean()),
            "distribution_buckets": gap_distribution,
            "top_10_longest_gaps": gap_df.sort_values("missing_hours", ascending=False)
            .head(10)
            .to_dict(orient="records"),
        }
    else:
        gap_stats = {
            "missing_period_count": 0,
            "total_missing_hours_from_gaps": 0.0,
            "min_missing_hours": 0.0,
            "max_missing_hours": 0.0,
            "median_missing_hours": 0.0,
            "mean_missing_hours": 0.0,
            "distribution_buckets": {},
            "top_10_longest_gaps": [],
        }

    seg_lengths = seg_df["length_hours"]
    segment_stats = {
        "segment_count": int(len(seg_df)),
        "min_length_hours": int(seg_lengths.min()),
        "max_length_hours": int(seg_lengths.max()),
        "median_length_hours": float(seg_lengths.median()),
        "mean_length_hours": float(seg_lengths.mean()),
        "segments_ge_25h": int((seg_lengths >= 25).sum()),
        "segments_ge_73h": int((seg_lengths >= 73).sum()),
    }

    missing_by_year = {
        str(k): int(v) for k, v in pd.Series(absent_grid).dt.year.value_counts().sort_index().items()
    }
    missing_by_month = {
        str(k): int(v)
        for k, v in pd.Series(absent_grid).dt.to_period("M").value_counts().sort_index().items()
    }

    continuity_report = {
        "earliest_timestamp": min_ts.isoformat(),
        "latest_timestamp": max_ts.isoformat(),
        "collection_duration_hours": float((max_ts - min_ts).total_seconds() / 3600.0),
        "collection_duration_days": float((max_ts - min_ts).total_seconds() / 86400.0),
        "unique_timestamp_count": int(len(ts_sorted)),
        "off_hour_timestamp_count": off_hour_count,
        "expected_nominal_hourly_timestamps": expected_hours,
        "absent_hourly_timestamps": absent_hours,
        "missing_hour_pct": missing_hour_pct,
        "intervals_equal_1h": intervals_eq_1h,
        "intervals_exceeding_1h": intervals_gt_1h,
        "intervals_below_1h": intervals_lt_1h,
        "missing_hours_by_year": missing_by_year,
        "missing_hours_by_month": missing_by_month,
        "contiguous_segments": segment_stats,
        "missing_periods": gap_stats,
    }
    return continuity_report, seg_df, gap_df


def count_feasible_windows(
    timestamps: pd.Series,
    window_length: int,
    horizon: int = 1,
) -> dict[str, int]:
    """Count feasible consecutive hourly windows of length L + horizon H."""
    ts_sorted = pd.Series(pd.to_datetime(timestamps)).dropna().drop_duplicates().sort_values()
    total_eligible = int(len(ts_sorted))
    if total_eligible == 0:
        return {
            "window_length_hours": window_length,
            "horizon_hours": horizon,
            "eligible_target_timestamps": 0,
            "valid_samples": 0,
            "rejected_total": 0,
            "rejected_due_to_discontinuity": 0,
        }

    # Represent timestamps as integer seconds since Unix epoch (resolution-independent across pandas 2/3)
    epoch = pd.Timestamp("1970-01-01")
    ts_secs = ((ts_sorted - epoch).dt.total_seconds()).round().astype("int64").tolist()
    ts_sec_set = set(ts_secs)
    min_sec = ts_secs[0]
    step_sec = 3600
    required_offsets = [k * step_sec for k in range(1, window_length + 1)]
    horizon_shift = (horizon - 1) * step_sec

    valid_count = 0
    targets_after_initial_offset = 0
    window_span_sec = window_length * step_sec

    for target_sec in ts_secs:
        if (target_sec - window_span_sec) >= min_sec:
            targets_after_initial_offset += 1
        history_end = target_sec - horizon_shift
        if all((history_end - offset) in ts_sec_set for offset in required_offsets):
            valid_count += 1

    return {
        "window_length_hours": window_length,
        "horizon_hours": horizon,
        "eligible_target_timestamps": total_eligible,
        "valid_samples": valid_count,
        "rejected_total": total_eligible - valid_count,
        "rejected_due_to_discontinuity": targets_after_initial_offset - valid_count,
    }


def assess_chronological_splits(
    timestamps: pd.Series,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    window_lengths: tuple[int, ...] = CANDIDATE_WINDOW_LENGTHS,
    horizon: int = 1,
) -> dict[str, Any]:
    """Evaluate deterministic chronological partition boundaries and window feasibility."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    ts_sorted = (
        pd.Series(pd.to_datetime(timestamps))
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    n = int(len(ts_sorted))
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    partitions = {
        "train": ts_sorted.iloc[:train_end].reset_index(drop=True),
        "val": ts_sorted.iloc[train_end:val_end].reset_index(drop=True),
        "test": ts_sorted.iloc[val_end:].reset_index(drop=True),
    }

    epoch = pd.Timestamp("1970-01-01")
    full_secs = ((ts_sorted - epoch).dt.total_seconds()).round().astype("int64").tolist()
    full_set = set(full_secs)
    step_sec = 3600
    horizon_shift = (horizon - 1) * step_sec

    partition_reports: dict[str, Any] = {}
    for name, part_ts in partitions.items():
        part_secs = ((part_ts - epoch).dt.total_seconds()).round().astype("int64").tolist()
        part_set = set(part_secs)
        conservative_counts: dict[str, int] = {}
        cross_boundary_counts: dict[str, int] = {}
        for L in window_lengths:
            offsets = [k * step_sec for k in range(1, L + 1)]
            cons_valid = 0
            cross_valid = 0
            for t_sec in part_secs:
                anchor = t_sec - horizon_shift
                if all((anchor - off) in part_set for off in offsets):
                    cons_valid += 1
                if all((anchor - off) in full_set for off in offsets):
                    cross_valid += 1
            conservative_counts[f"L{L}"] = cons_valid
            cross_boundary_counts[f"L{L}"] = cross_valid

        partition_reports[name] = {
            "timestamp_count": int(len(part_ts)),
            "ratio_actual": float(len(part_ts) / n) if n > 0 else 0.0,
            "start_timestamp": part_ts.iloc[0].isoformat() if not part_ts.empty else None,
            "end_timestamp": part_ts.iloc[-1].isoformat() if not part_ts.empty else None,
            "conservative_within_partition_windows": conservative_counts,
            "cross_boundary_target_assigned_windows": cross_boundary_counts,
        }

    return {
        "policy": {
            "method": "chronological",
            "configured_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "recommended_window_policy": "conservative_within_partition",
        },
        "total_eligible_unique_timestamps": n,
        "partitions": partition_reports,
    }


def _audit_numerical_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect traffic and weather fields for clearly invalid vs suspicious values."""
    work = pd.DataFrame(
        {col: pd.to_numeric(df[col], errors="coerce") for col in NUMERIC_COLUMNS if col in df.columns}
    )
    tv = work["traffic_volume"]
    temp = work["temp"]
    rain = work["rain_1h"]
    snow = work["snow_1h"]
    clouds = work["clouds_all"]

    p99_traffic = float(np.nanpercentile(tv.dropna(), 99)) if tv.notna().any() else 0.0
    p999_traffic = float(np.nanpercentile(tv.dropna(), 99.9)) if tv.notna().any() else 0.0

    # Check how many valid traffic rows coincide with invalid weather fields
    invalid_weather_mask = (
        (temp <= 0.0) | (rain < 0.0) | (snow < 0.0) | (clouds < 0.0) | (clouds > 100.0)
    )
    valid_traffic_mask = tv.notna() & np.isfinite(tv) & (tv >= 0.0)

    return {
        "clearly_invalid_values": {
            "negative_traffic_volume_count": int((tv < 0).sum()),
            "non_finite_traffic_volume_count": int((~np.isfinite(tv)).sum()),
            "temp_le_zero_kelvin_count": int((temp <= 0.0).sum()),
            "temp_le_zero_kelvin_values": [
                float(x) for x in temp[temp <= 0.0].head(10).tolist()
            ],
            "negative_rain_1h_count": int((rain < 0.0).sum()),
            "negative_snow_1h_count": int((snow < 0.0).sum()),
            "clouds_outside_0_100_count": int(((clouds < 0.0) | (clouds > 100.0)).sum()),
        },
        "suspicious_weather_observations": {
            "temp_below_200K_positive_count": int(((temp > 0.0) & (temp < 200.0)).sum()),
            "temp_above_330K_count": int((temp > 330.0).sum()),
            "rain_1h_gt_100mm_count": int((rain > 100.0).sum()),
            "rain_1h_gt_100mm_values": [float(x) for x in rain[rain > 100.0].tolist()],
            "snow_1h_gt_50mm_count": int((snow > 50.0).sum()),
        },
        "valid_traffic_observations": {
            "zero_traffic_volume_count": int((tv == 0).sum()),
            "traffic_gt_p99_count": int((tv > p99_traffic).sum()),
            "traffic_p99_threshold": p99_traffic,
            "traffic_gt_p999_count": int((tv > p999_traffic).sum()),
            "traffic_p999_threshold": p999_traffic,
            "valid_traffic_rows_with_invalid_weather": int(
                (valid_traffic_mask & invalid_weather_mask).sum()
            ),
        },
        "numeric_ranges": {
            col: {
                "min": float(work[col].min()),
                "max": float(work[col].max()),
                "mean": float(work[col].mean()),
                "median": float(work[col].median()),
            }
            for col in work.columns
        },
    }


def _check_dst_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect local-time DST transition signatures without altering timestamps."""
    ts = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce").dropna()
    ts_counts = ts.value_counts()
    repeated_nov = [
        t.isoformat()
        for t in sorted(ts_counts[ts_counts > 1].index)
        if t.month == 11 and t.hour in (0, 1, 2)
    ]
    # Check 2-hour gaps in March between 00:00 and 04:00 (spring-forward signature)
    ts_unique = ts.drop_duplicates().sort_values().reset_index(drop=True)
    march_spring_gaps: list[str] = []
    for idx in range(1, len(ts_unique)):
        prev_t = ts_unique.iloc[idx - 1]
        curr_t = ts_unique.iloc[idx]
        if (
            prev_t.month == 3
            and curr_t.month == 3
            and prev_t.day == curr_t.day
            and (curr_t - prev_t) == pd.Timedelta(hours=2)
            and prev_t.hour == 1
            and curr_t.hour == 3
        ):
            march_spring_gaps.append(prev_t.date().isoformat())

    return {
        "november_early_morning_repeated_timestamps_count": len(repeated_nov),
        "november_early_morning_repeated_timestamps_sample": repeated_nov[:10],
        "march_spring_forward_1am_to_3am_2h_gaps_count": len(march_spring_gaps),
        "march_spring_forward_dates": march_spring_gaps,
    }


def run_dataset_audit(
    config_path: str | Path = "configs/default.yaml",
    dataset_path: str | Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run full independent D2 audit and optionally write required metrics artifacts."""
    cfg = load_config(config_path)
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    ds_path = (
        resolve_project_path(dataset_path)
        if dataset_path is not None
        else (raw_dir / cfg["dataset"]["expected_filename"])
    )
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    source_sha256 = compute_sha256(ds_path)
    raw_df = load_raw_csv(ds_path)
    schema_report = validate_schema(raw_df, raise_on_structural_error=True)

    # A. Dataset dimensions
    parsed_ts_all = pd.to_datetime(raw_df[TIMESTAMP_COLUMN], errors="coerce")
    valid_ts_all = parsed_ts_all.dropna()
    earliest_ts = valid_ts_all.min()
    latest_ts = valid_ts_all.max()
    dimensions = {
        "raw_row_count": int(len(raw_df)),
        "column_count": int(raw_df.shape[1]),
        "columns": [str(c) for c in raw_df.columns],
        "expected_columns_match": [str(c) for c in raw_df.columns] == list(EXPECTED_COLUMNS),
        "memory_usage_bytes": int(raw_df.memory_usage(deep=True).sum()),
        "memory_usage_mb": round(float(raw_df.memory_usage(deep=True).sum()) / (1024**2), 4),
        "raw_dtypes": schema_report.raw_dtypes,
        "parsed_dtypes": schema_report.parsed_dtypes,
        "earliest_valid_timestamp": earliest_ts.isoformat(),
        "latest_valid_timestamp": latest_ts.isoformat(),
        "collection_duration_hours": float((latest_ts - earliest_ts).total_seconds() / 3600.0),
        "collection_duration_days": float((latest_ts - earliest_ts).total_seconds() / 86400.0),
    }

    # B. Missing values
    holiday_none_count = int((raw_df["holiday"].astype(str).str.strip() == "None").sum())
    missing_report = {
        "null_counts_per_column": schema_report.null_counts,
        "empty_string_counts_per_column": schema_report.empty_string_counts,
        "non_numeric_counts_per_column": schema_report.non_numeric_counts,
        "infinite_counts_per_column": schema_report.infinite_counts,
        "invalid_timestamp_count": schema_report.invalid_timestamp_count,
        "missing_traffic_target_count": int(
            pd.to_numeric(raw_df["traffic_volume"], errors="coerce").isna().sum()
        ),
        "holiday_none_literal_count": holiday_none_count,
        "holiday_none_semantics": (
            "Literal string 'None' denotes a non-holiday observation and is preserved as a valid "
            "category rather than treated as missing data."
        ),
    }

    # C. Duplicate & conflicting records + consolidated eligible series
    consolidated_df, duplicate_report = consolidate_unique_timestamps(raw_df)

    # D. Temporal continuity: both all unique valid timestamps and consolidated eligible timestamps
    continuity_all_unique, seg_all_df, gap_all_df = analyze_temporal_continuity(valid_ts_all)
    continuity_eligible, seg_elig_df, gap_elig_df = analyze_temporal_continuity(
        consolidated_df["_parsed_ts"]
    )
    dst_signatures = _check_dst_patterns(raw_df)

    # E. Numerical quality
    numerical_quality = _audit_numerical_quality(raw_df)

    # F. Traffic volume statistics (raw vs consolidated)
    raw_traffic_stats = _compute_traffic_stats(raw_df["traffic_volume"])
    consolidated_traffic_stats = _compute_traffic_stats(consolidated_df["_traffic_num"])

    # Section 9: Forecasting-window feasibility
    horizon = int(cfg["forecasting"]["forecast_horizon"])
    window_feasibility = [
        count_feasible_windows(
            consolidated_df["_parsed_ts"], window_length=w_len, horizon=horizon
        )
        for w_len in CANDIDATE_WINDOW_LENGTHS
    ]

    # Section 10: Preliminary chronological split feasibility
    split_cfg = cfg["splitting"]
    split_feasibility = assess_chronological_splits(
        consolidated_df["_parsed_ts"],
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        window_lengths=CANDIDATE_WINDOW_LENGTHS,
        horizon=horizon,
    )

    audit_report: dict[str, Any] = {
        "dataset_metadata": {
            "name": cfg["dataset"]["name"],
            "dataset_id": cfg["dataset"]["dataset_id"],
            "doi": cfg["dataset"]["doi"],
            "license": cfg["dataset"]["license"],
            "source_file": ds_path.name,
            "source_sha256": source_sha256,
            "timezone_note": cfg["dataset"].get("timezone_note", ""),
        },
        "schema_validation": schema_report.to_dict(),
        "dimensions": dimensions,
        "missing_values": missing_report,
        "duplicates_and_conflicts": duplicate_report,
        "temporal_continuity": {
            "all_valid_unique_timestamps": continuity_all_unique,
            "eligible_non_conflicting_timestamps": continuity_eligible,
            "dst_signatures": dst_signatures,
        },
        "numerical_quality": numerical_quality,
        "traffic_volume_statistics": {
            "raw_rows": raw_traffic_stats,
            "consolidated_eligible_unique_timestamps": consolidated_traffic_stats,
        },
        "forecasting_window_feasibility": window_feasibility,
        "chronological_split_feasibility": split_feasibility,
    }

    if write_outputs:
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "data_audit.json").write_text(
            json.dumps(audit_report, indent=2), encoding="utf-8"
        )

        # window_feasibility.csv
        wf_df = pd.DataFrame(window_feasibility)
        wf_df.to_csv(metrics_dir / "window_feasibility.csv", index=False)

        # traffic_summary.csv (raw vs consolidated summary table)
        summary_rows = []
        for view_name, stats in (
            ("raw_rows", raw_traffic_stats),
            ("consolidated_unique_timestamps", consolidated_traffic_stats),
        ):
            row = {k: v for k, v in stats.items() if k != "percentiles"}
            row.update(stats.get("percentiles", {}))
            row["view"] = view_name
            summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(metrics_dir / "traffic_summary.csv", index=False)

        # temporal_gap_summary.csv
        gap_export = gap_all_df.copy()
        gap_export.to_csv(metrics_dir / "temporal_gap_summary.csv", index=False)

        logger.info("Audit artifacts written to %s", metrics_dir)

    return audit_report
