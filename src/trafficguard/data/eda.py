"""Exploratory data analysis and publication-quality plotting for TrafficGuard (Phase D2)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from trafficguard.data.audit import (
    analyze_temporal_continuity,
    consolidate_unique_timestamps,
)
from trafficguard.data.schema import load_raw_csv
from trafficguard.utils.config import load_config, resolve_project_path

logger = logging.getLogger(__name__)

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _configure_plot_style() -> None:
    """Configure consistent publication-quality Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> dict[str, str]:
    """Save a figure in both PNG (300 DPI) and SVG formats and close it."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "svg": str(svg_path)}


def generate_eda_artifacts(
    config_path: str | Path = "configs/default.yaml",
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the 10 required EDA figures and underlying aggregated data CSVs."""
    cfg = load_config(config_path)
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    ds_path = (
        resolve_project_path(dataset_path)
        if dataset_path is not None
        else (raw_dir / cfg["dataset"]["expected_filename"])
    )
    fig_dir = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else (resolve_project_path(cfg["paths"]["figures"]) / "eda")
    )
    agg_dir = fig_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    _configure_plot_style()
    raw_df = load_raw_csv(ds_path)
    df, dup_report = consolidate_unique_timestamps(raw_df)
    continuity, seg_df, gap_df = analyze_temporal_continuity(df["_parsed_ts"])

    ts = df["_parsed_ts"]
    df["hour"] = ts.dt.hour
    df["weekday_idx"] = ts.dt.weekday
    df["weekday"] = ts.dt.day_name()
    df["is_weekend"] = df["weekday_idx"] >= 5
    df["month_num"] = ts.dt.month
    df["month_abbr"] = ts.dt.strftime("%b")
    df["year_month"] = ts.dt.to_period("M").astype(str)

    outputs: dict[str, Any] = {
        "consolidated_row_count": int(len(df)),
        "excluded_conflicting_timestamp_groups": dup_report["conflicting_traffic_groups"],
        "excluded_conflicting_rows": dup_report["conflicting_timestamp_rows"],
        "figures": {},
        "aggregated_csvs": {},
    }

    # 1. Historical traffic volume over time (daily mean + 7-day rolling mean)
    daily_df = (
        df.set_index("_parsed_ts")["_traffic_num"]
        .resample("1D")
        .agg(["mean", "min", "max", "count"])
        .dropna(subset=["mean"])
        .reset_index()
    )
    daily_df["rolling_7d_mean"] = daily_df["mean"].rolling(7, min_periods=1).mean()
    daily_csv = agg_dir / "01_daily_traffic_over_time.csv"
    daily_df.to_csv(daily_csv, index=False)
    outputs["aggregated_csvs"]["01_daily_traffic_over_time"] = str(daily_csv)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(
        daily_df["_parsed_ts"],
        daily_df["mean"],
        color="#6baed6",
        alpha=0.55,
        linewidth=0.8,
        label="Daily Mean",
    )
    ax.plot(
        daily_df["_parsed_ts"],
        daily_df["rolling_7d_mean"],
        color="#08519c",
        linewidth=1.8,
        label="7-Day Rolling Mean",
    )
    ax.set_title("Historical Westbound I-94 Traffic Volume Over Time (Daily Mean)")
    ax.set_xlabel("Date (Local Time)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    outputs["figures"]["01_traffic_volume_over_time"] = _save_figure(
        fig, fig_dir, "01_traffic_volume_over_time"
    )

    # 2. Traffic volume distribution
    hist_counts, hist_edges = np.histogram(df["_traffic_num"], bins=40)
    dist_df = pd.DataFrame(
        {
            "bin_left": hist_edges[:-1],
            "bin_right": hist_edges[1:],
            "count": hist_counts,
        }
    )
    dist_csv = agg_dir / "02_traffic_volume_distribution.csv"
    dist_df.to_csv(dist_csv, index=False)
    outputs["aggregated_csvs"]["02_traffic_volume_distribution"] = str(dist_csv)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(df["_traffic_num"], bins=40, kde=True, color="#2b8cbe", ax=ax)
    mean_v = float(df["_traffic_num"].mean())
    med_v = float(df["_traffic_num"].median())
    ax.axvline(mean_v, color="#d95f0e", linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.0f}")
    ax.axvline(med_v, color="#31a354", linestyle=":", linewidth=1.8, label=f"Median: {med_v:.0f}")
    ax.set_title("Distribution of Consolidated Hourly Traffic Volume")
    ax.set_xlabel("Traffic Volume (vehicles/hour)")
    ax.set_ylabel("Hourly Observation Count")
    ax.legend(frameon=True)
    outputs["figures"]["02_traffic_volume_distribution"] = _save_figure(
        fig, fig_dir, "02_traffic_volume_distribution"
    )

    # 3. Average traffic volume by hour of day
    hourly_df = (
        df.groupby("hour")["_traffic_num"]
        .agg(["count", "mean", "std", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        .reset_index()
    )
    hourly_df.columns = ["hour", "count", "mean", "std", "median", "q25", "q75"]
    hourly_csv = agg_dir / "03_hourly_traffic_profile.csv"
    hourly_df.to_csv(hourly_csv, index=False)
    outputs["aggregated_csvs"]["03_hourly_traffic_profile"] = str(hourly_csv)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.fill_between(
        hourly_df["hour"],
        hourly_df["q25"],
        hourly_df["q75"],
        color="#9ecae1",
        alpha=0.45,
        label="Interquartile Range (25th–75th pct)",
    )
    ax.plot(
        hourly_df["hour"],
        hourly_df["mean"],
        marker="o",
        color="#08519c",
        linewidth=2.0,
        label="Mean Traffic Volume",
    )
    ax.plot(
        hourly_df["hour"],
        hourly_df["median"],
        linestyle="--",
        color="#e6550d",
        linewidth=1.5,
        label="Median Traffic Volume",
    )
    ax.set_xticks(range(24))
    ax.set_title("Average Traffic Volume by Hour of Day")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    outputs["figures"]["03_hourly_traffic_profile"] = _save_figure(
        fig, fig_dir, "03_hourly_traffic_profile"
    )

    # 4. Average traffic volume by weekday
    weekday_df = (
        df.groupby(["weekday_idx", "weekday"])["_traffic_num"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
        .sort_values("weekday_idx")
    )
    weekday_csv = agg_dir / "04_weekday_traffic_profile.csv"
    weekday_df.to_csv(weekday_csv, index=False)
    outputs["aggregated_csvs"]["04_weekday_traffic_profile"] = str(weekday_csv)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    colors = ["#2b8cbe" if idx < 5 else "#fc8d59" for idx in weekday_df["weekday_idx"]]
    ax.bar(
        weekday_df["weekday"],
        weekday_df["mean"],
        yerr=weekday_df["std"],
        capsize=4,
        color=colors,
        alpha=0.9,
        edgecolor="#333333",
        linewidth=0.6,
    )
    ax.set_title("Average Hourly Traffic Volume by Day of Week (±1 SD)")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.tick_params(axis="x", rotation=20)
    outputs["figures"]["04_weekday_traffic_profile"] = _save_figure(
        fig, fig_dir, "04_weekday_traffic_profile"
    )

    # 5. Weekday versus weekend hourly traffic profiles
    wk_df = (
        df.groupby(["is_weekend", "hour"])["_traffic_num"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )
    wk_df["day_type"] = np.where(wk_df["is_weekend"], "Weekend (Sat–Sun)", "Weekday (Mon–Fri)")
    wk_csv = agg_dir / "05_weekday_vs_weekend_hourly.csv"
    wk_df.to_csv(wk_csv, index=False)
    outputs["aggregated_csvs"]["05_weekday_vs_weekend_hourly"] = str(wk_csv)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for day_type, color in (
        ("Weekday (Mon–Fri)", "#08519c"),
        ("Weekend (Sat–Sun)", "#d94801"),
    ):
        sub = wk_df[wk_df["day_type"] == day_type].sort_values("hour")
        ax.plot(sub["hour"], sub["mean"], marker="o", linewidth=2.0, color=color, label=day_type)
        ax.fill_between(
            sub["hour"],
            np.maximum(0, sub["mean"] - sub["std"]),
            sub["mean"] + sub["std"],
            color=color,
            alpha=0.14,
        )
    ax.set_xticks(range(24))
    ax.set_title("Weekday vs. Weekend Hourly Traffic Profiles (Mean ± 1 SD)")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    outputs["figures"]["05_weekday_vs_weekend_hourly"] = _save_figure(
        fig, fig_dir, "05_weekday_vs_weekend_hourly"
    )

    # 6. Monthly / seasonal traffic patterns
    monthly_df = (
        df.groupby(["month_num", "month_abbr"])["_traffic_num"]
        .agg(["count", "mean", "std", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        .reset_index()
        .sort_values("month_num")
    )
    monthly_df.columns = ["month_num", "month_abbr", "count", "mean", "std", "median", "q25", "q75"]
    monthly_csv = agg_dir / "06_monthly_seasonal_traffic.csv"
    monthly_df.to_csv(monthly_csv, index=False)
    outputs["aggregated_csvs"]["06_monthly_seasonal_traffic"] = str(monthly_csv)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.fill_between(
        monthly_df["month_abbr"],
        monthly_df["q25"],
        monthly_df["q75"],
        color="#a1d99b",
        alpha=0.45,
        label="Interquartile Range (25th–75th pct)",
    )
    ax.plot(
        monthly_df["month_abbr"],
        monthly_df["mean"],
        marker="s",
        color="#238b45",
        linewidth=2.0,
        label="Monthly Mean",
    )
    ax.plot(
        monthly_df["month_abbr"],
        monthly_df["median"],
        linestyle="--",
        color="#005a32",
        linewidth=1.5,
        label="Monthly Median",
    )
    ax.set_title("Monthly / Seasonal Traffic Volume Patterns")
    ax.set_xlabel("Month")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    outputs["figures"]["06_monthly_seasonal_traffic"] = _save_figure(
        fig, fig_dir, "06_monthly_seasonal_traffic"
    )

    # 7. Hour-by-weekday traffic heatmap
    heat_df = (
        df.pivot_table(
            index="weekday",
            columns="hour",
            values="_traffic_num",
            aggfunc="mean",
        )
        .reindex(WEEKDAY_ORDER)
    )
    heat_csv = agg_dir / "07_hour_by_weekday_heatmap.csv"
    heat_df.to_csv(heat_csv)
    outputs["aggregated_csvs"]["07_hour_by_weekday_heatmap"] = str(heat_csv)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.heatmap(
        heat_df,
        cmap="YlGnBu",
        cbar_kws={"label": "Mean Traffic Volume (vehicles/hour)"},
        ax=ax,
    )
    ax.set_title("Mean Hourly Traffic Volume by Day of Week and Hour")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Day of Week")
    outputs["figures"]["07_hour_by_weekday_heatmap"] = _save_figure(
        fig, fig_dir, "07_hour_by_weekday_heatmap"
    )

    # 8. Missing timestamp distribution over calendar months
    nominal_grid = pd.date_range(
        start=df["_parsed_ts"].min(), end=df["_parsed_ts"].max(), freq="1h"
    )
    observed_set = set(df["_parsed_ts"])
    grid_df = pd.DataFrame({"timestamp": nominal_grid})
    grid_df["is_missing"] = ~grid_df["timestamp"].isin(observed_set)
    grid_df["year_month"] = grid_df["timestamp"].dt.to_period("M").astype(str)
    missing_month_df = (
        grid_df.groupby("year_month")
        .agg(expected_hours=("is_missing", "count"), missing_hours=("is_missing", "sum"))
        .reset_index()
    )
    missing_month_df["missing_pct"] = (
        missing_month_df["missing_hours"] / missing_month_df["expected_hours"] * 100.0
    )
    missing_month_csv = agg_dir / "08_missing_timestamp_distribution.csv"
    missing_month_df.to_csv(missing_month_csv, index=False)
    outputs["aggregated_csvs"]["08_missing_timestamp_distribution"] = str(missing_month_csv)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    x_idx = np.arange(len(missing_month_df))
    ax.bar(x_idx, missing_month_df["missing_hours"], color="#e34a33", width=0.8)
    tick_step = max(1, len(x_idx) // 18)
    ax.set_xticks(x_idx[::tick_step])
    ax.set_xticklabels(missing_month_df["year_month"].iloc[::tick_step], rotation=45, ha="right")
    ax.set_title("Absent Hourly Timestamps by Calendar Month (Consolidated Eligible Grid)")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Missing Hourly Slots (hours)")
    outputs["figures"]["08_missing_timestamp_distribution"] = _save_figure(
        fig, fig_dir, "08_missing_timestamp_distribution"
    )

    # 9. Missing interval duration distribution
    gap_buckets = continuity["missing_periods"]["distribution_buckets"]
    gap_dist_df = pd.DataFrame(
        [{"duration_bucket": k, "gap_count": v} for k, v in gap_buckets.items()]
    )
    gap_dist_csv = agg_dir / "09_missing_interval_duration_distribution.csv"
    gap_dist_df.to_csv(gap_dist_csv, index=False)
    outputs["aggregated_csvs"]["09_missing_interval_duration_distribution"] = str(gap_dist_csv)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    bars = ax.bar(
        gap_dist_df["duration_bucket"],
        gap_dist_df["gap_count"],
        color="#de2d26",
        alpha=0.88,
        edgecolor="#333333",
        linewidth=0.6,
    )
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Distribution of Contiguous Missing-Interval Durations")
    ax.set_xlabel("Missing Gap Duration Bucket")
    ax.set_ylabel("Number of Gap Episodes")
    outputs["figures"]["09_missing_interval_duration_distribution"] = _save_figure(
        fig, fig_dir, "09_missing_interval_duration_distribution"
    )

    # 10. Distribution of continuous observation-segment lengths
    seg_csv = agg_dir / "10_continuous_segment_lengths.csv"
    seg_df.to_csv(seg_csv, index=False)
    outputs["aggregated_csvs"]["10_continuous_segment_lengths"] = str(seg_csv)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    seg_lengths = seg_df["length_hours"]
    log_bins = np.logspace(0, np.log10(max(2.0, float(seg_lengths.max()))), 30)
    ax.hist(seg_lengths, bins=log_bins, color="#3182bd", edgecolor="#ffffff", linewidth=0.5)
    ax.set_xscale("log")
    ax.axvline(
        25,
        color="#d95f0e",
        linestyle="--",
        linewidth=1.8,
        label="Min length for 24h window + 1h target (25h)",
    )
    ax.set_title("Distribution of Continuous Hourly Observation-Segment Lengths")
    ax.set_xlabel("Contiguous Segment Length (hours, log scale)")
    ax.set_ylabel("Number of Contiguous Segments")
    ax.legend(frameon=True)
    outputs["figures"]["10_continuous_segment_lengths"] = _save_figure(
        fig, fig_dir, "10_continuous_segment_lengths"
    )

    manifest_out = fig_dir / "eda_manifest.json"
    manifest_out.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    logger.info("Generated 10 EDA figures and aggregated data tables in %s", fig_dir)
    return outputs


def generate_preprocessing_figures(
    cleaned_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_arrays: Any,
    cleaning_report: dict[str, Any],
    total_24h_before_partition: int,
    total_24h_partitioned: int,
    output_dir: str | Path,
) -> dict[str, dict[str, str]]:
    """Generate the 6 required D3 preprocessing verification visualizations."""
    _configure_plot_style()
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, dict[str, str]] = {}

    # 1. Dataset cleaning and sample-count progression
    stages = [
        "Raw CSV\nRows",
        "After Exact\nDedup",
        "Unique Valid\nTimestamps",
        "Global 24h+1h\nWindows",
        "Partitioned\n24h+1h Windows",
    ]
    counts = [
        int(cleaning_report["raw_row_count"]),
        int(cleaning_report["raw_row_count"]) - int(cleaning_report["exact_duplicate_rows_removed"]),
        int(cleaning_report["final_unique_timestamps"]),
        int(total_24h_before_partition),
        int(total_24h_partitioned),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(
        stages,
        counts,
        color=["#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
        edgecolor="#222222",
        linewidth=0.7,
    )
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.14)
    ax.set_title("Dataset Cleaning and Forecasting-Sample Progression")
    ax.set_ylabel("Record / Sample Count")
    generated["01_cleaning_and_sample_progression"] = _save_figure(
        fig, fig_dir, "01_cleaning_and_sample_progression"
    )

    # 2. Chronological train, validation, and test periods
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for label, part_df, color in (
        ("Train (60%)", train_df, "#2b8cbe"),
        ("Validation (20%)", val_df, "#fe9929"),
        ("Test (20%)", test_df, "#31a354"),
    ):
        daily = (
            part_df.assign(date_time=pd.to_datetime(part_df["date_time"]))
            .set_index("date_time")["traffic_volume"]
            .resample("1D")
            .mean()
            .dropna()
        )
        ax.plot(daily.index, daily.values, linewidth=1.0, color=color, label=label)

    val_start = pd.to_datetime(val_df["date_time"].iloc[0])
    test_start = pd.to_datetime(test_df["date_time"].iloc[0])
    ax.axvline(val_start, color="#333333", linestyle="--", linewidth=1.4)
    ax.axvline(test_start, color="#333333", linestyle=":", linewidth=1.6)
    ax.set_title("Chronological Train / Validation / Test Partitions (Daily Mean Traffic)")
    ax.set_xlabel("Date (Local Time)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    generated["02_chronological_splits"] = _save_figure(fig, fig_dir, "02_chronological_splits")

    # 3. Example valid 24-hour historical window and its next-hour target (actual train sample)
    sample_idx = min(100, len(train_arrays.X) - 1)
    hist_raw = train_arrays.traffic_raw[sample_idx]
    target_raw = float(train_arrays.y_raw[sample_idx, 0])
    start_ts = pd.Timestamp(train_arrays.window_start_timestamps[sample_idx])
    target_ts = pd.Timestamp(train_arrays.target_timestamps[sample_idx])
    hours_axis = np.arange(-24, 0)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(
        hours_axis,
        hist_raw,
        marker="o",
        color="#08519c",
        linewidth=1.8,
        label="24h Historical Input [t-24 .. t-1]",
    )
    ax.scatter(
        [0],
        [target_raw],
        color="#de2d26",
        s=90,
        zorder=5,
        label=f"Next-Hour Target at t ({target_ts:%Y-%m-%d %H:%M})",
    )
    ax.plot([-1, 0], [hist_raw[-1], target_raw], linestyle="--", color="#de2d26", linewidth=1.2)
    ax.axvline(-0.5, color="#666666", linestyle=":", linewidth=1.2)
    ax.set_title(f"Example Genuine 24-Hour Window & Next-Hour Target (Start: {start_ts:%Y-%m-%d %H:%M})")
    ax.set_xlabel("Relative Offset from Target Timestamp t (hours)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.set_xticks(list(range(-24, 1, 2)))
    ax.legend(frameon=True)
    generated["03_example_24h_window_and_target"] = _save_figure(
        fig, fig_dir, "03_example_24h_window_and_target"
    )

    # 4. Original versus standardized training traffic distribution (training split only)
    train_raw_vals = pd.to_numeric(train_df["traffic_volume"]).to_numpy(dtype=np.float64)
    train_std_vals = (train_raw_vals - np.mean(train_raw_vals)) / np.std(train_raw_vals, ddof=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.histplot(train_raw_vals, bins=35, kde=True, color="#2b8cbe", ax=axes[0])
    axes[0].set_title("Training Traffic Volume (Original Scale)")
    axes[0].set_xlabel("Traffic Volume (vehicles/hour)")
    axes[0].set_ylabel("Observation Count")

    sns.histplot(train_std_vals, bins=35, kde=True, color="#31a354", ax=axes[1])
    axes[1].set_title("Training Traffic Volume (Z-Score Standardized)")
    axes[1].set_xlabel("Standardized Traffic Volume (z-score)")
    axes[1].set_ylabel("Observation Count")
    fig.suptitle("Training-Only Standardization Comparison (60% Training Partition)", y=1.02)
    generated["04_original_vs_standardized_traffic"] = _save_figure(
        fig, fig_dir, "04_original_vs_standardized_traffic"
    )

    # 5. Cyclical encoding of hour-of-day features (mathematical illustration)
    hours = np.arange(24)
    h_sin = np.sin(2.0 * np.pi * hours / 24.0)
    h_cos = np.cos(2.0 * np.pi * hours / 24.0)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color="#cccccc", linestyle="--", linewidth=1.0)
    ax.scatter(h_cos, h_sin, c=hours, cmap="twilight", s=70, edgecolors="#222222", zorder=4)
    for hr, xc, ys in zip(hours, h_cos, h_sin, strict=True):
        ax.annotate(f"{hr:02d}h", (xc * 1.11, ys * 1.11), ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect("equal")
    ax.set_title("Cyclical Hour-of-Day Feature Encoding (Mathematical Illustration)")
    ax.set_xlabel("hour_cos = cos(2π · hour / 24)")
    ax.set_ylabel("hour_sin = sin(2π · hour / 24)")
    generated["05_cyclical_hour_encoding"] = _save_figure(
        fig, fig_dir, "05_cyclical_hour_encoding"
    )

    # 6. Cyclical encoding of weekday features (mathematical illustration)
    weekdays = np.arange(7)
    wd_labels = ["Mon (0)", "Tue (1)", "Wed (2)", "Thu (3)", "Fri (4)", "Sat (5)", "Sun (6)"]
    w_sin = np.sin(2.0 * np.pi * weekdays / 7.0)
    w_cos = np.cos(2.0 * np.pi * weekdays / 7.0)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.plot(np.cos(theta), np.sin(theta), color="#cccccc", linestyle="--", linewidth=1.0)
    wd_colors = ["#2b8cbe"] * 5 + ["#fe9929"] * 2
    ax.scatter(w_cos, w_sin, c=wd_colors, s=100, edgecolors="#222222", zorder=4)
    for lbl, xc, ys in zip(wd_labels, w_cos, w_sin, strict=True):
        ax.annotate(lbl, (xc * 1.15, ys * 1.15), ha="center", va="center", fontsize=9)
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.set_title("Cyclical Weekday Feature Encoding (Mathematical Illustration)")
    ax.set_xlabel("weekday_cos = cos(2π · weekday / 7)")
    ax.set_ylabel("weekday_sin = sin(2π · weekday / 7)")
    generated["06_cyclical_weekday_encoding"] = _save_figure(
        fig, fig_dir, "06_cyclical_weekday_encoding"
    )

    return generated
