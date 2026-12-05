"""Robustness degradation, outage position, severity, held-out, and baseline analyses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trafficguard.evaluation.aggregation import (
    _sample_std,
    aggregate_macro_conditions,
    summarize_run_macro_conditions,
)
from trafficguard.evaluation.metrics import compute_relative_robustness_degradation


def compute_robustness_degradation_table(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-run and seed-aggregated relative degradation (%) relative to each run's clean MAE."""
    clean_map = (
        per_run_df[per_run_df["scenario_id"] == "clean"].set_index("run_id")["mae"].to_dict()
    )

    enriched = per_run_df.copy()
    rel_vals: list[float] = []
    abs_deltas: list[float] = []
    clean_maes: list[float] = []
    for _, row in enriched.iterrows():
        rid = str(row["run_id"])
        c_mae = float(clean_map[rid])
        s_mae = float(row["mae"])
        rel = compute_relative_robustness_degradation(s_mae, c_mae)
        clean_maes.append(c_mae)
        abs_deltas.append(s_mae - c_mae)
        rel_vals.append(float(rel) if rel is not None else float("nan"))

    enriched["clean_mae"] = clean_maes
    enriched["abs_degradation_mae"] = abs_deltas
    enriched["relative_degradation_pct"] = rel_vals

    group_cols = [
        "model_kind",
        "architecture",
        "version",
        "scenario_id",
        "pattern",
        "missing_count",
        "is_held_out",
    ]
    rows: list[dict[str, Any]] = []
    for key, grp in enriched.groupby(group_cols, sort=False):
        m_kind, arch, ver, sid, pat, miss_cnt, is_held = key
        rows.append(
            {
                "model_kind": str(m_kind),
                "architecture": str(arch),
                "version": str(ver),
                "scenario_id": str(sid),
                "pattern": str(pat),
                "missing_count": int(miss_cnt),
                "is_held_out": bool(is_held),
                "n_seeds": int(len(grp)),
                "clean_mae_mean": float(grp["clean_mae"].mean()),
                "scenario_mae_mean": float(grp["mae"].mean()),
                "scenario_mae_std": _sample_std(grp["mae"]),
                "abs_degradation_mae_mean": float(grp["abs_degradation_mae"].mean()),
                "relative_degradation_pct_mean": float(grp["relative_degradation_pct"].mean()),
                "relative_degradation_pct_std": _sample_std(grp["relative_degradation_pct"]),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["model_kind", "architecture", "version", "is_held_out", "pattern", "missing_count"],
            ascending=[False, True, True, True, True, True],
        )
        .reset_index(drop=True)
    )


def compute_outage_position_analysis(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze RQ3: effect of outage pattern (early, middle, recent, random, two_burst) and k."""
    degrad_df = compute_robustness_degradation_table(per_run_df)
    pos_df = degrad_df[degrad_df["pattern"] != "clean"].copy()
    return pos_df.sort_values(
        ["model_kind", "architecture", "version", "pattern", "missing_count"],
        ascending=[False, True, True, True, True],
    ).reset_index(drop=True)


def compute_severity_analysis(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate performance across outage severities k in {0, 3, 6, 9, 12} (primary patterns)."""
    prim = per_run_df[~per_run_df["is_held_out"]].copy()
    # First average per run across patterns at each severity level so each seed contributes once.
    per_run_sev = prim.groupby(
        ["run_id", "model_kind", "architecture", "version", "seed", "missing_count"], as_index=False
    ).agg(mae=("mae", "mean"), rmse=("rmse", "mean"))
    clean_lookup = (
        per_run_sev[per_run_sev["missing_count"] == 0].set_index("run_id")["mae"].to_dict()
    )
    per_run_sev["delta_vs_clean_mae"] = [
        float(r["mae"]) - float(clean_lookup[str(r["run_id"])]) for _, r in per_run_sev.iterrows()
    ]
    per_run_sev["rel_degradation_pct"] = [
        100.0
        * (float(r["mae"]) - float(clean_lookup[str(r["run_id"])]))
        / float(clean_lookup[str(r["run_id"])])
        for _, r in per_run_sev.iterrows()
    ]

    rows: list[dict[str, Any]] = []
    for (m_kind, arch, ver, k), grp in per_run_sev.groupby(
        ["model_kind", "architecture", "version", "missing_count"], sort=False
    ):
        rows.append(
            {
                "model_kind": str(m_kind),
                "architecture": str(arch),
                "version": str(ver),
                "missing_count": int(k),
                "n_seeds": int(len(grp)),
                "mae_mean": float(grp["mae"].mean()),
                "mae_std": _sample_std(grp["mae"]),
                "rmse_mean": float(grp["rmse"].mean()),
                "rmse_std": _sample_std(grp["rmse"]),
                "delta_vs_clean_mae_mean": float(grp["delta_vs_clean_mae"].mean()),
                "rel_degradation_pct_mean": float(grp["rel_degradation_pct"].mean()),
                "mae_slope_per_missing_hr": (
                    float(grp["delta_vs_clean_mae"].mean() / int(k)) if int(k) > 0 else 0.0
                ),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["model_kind", "architecture", "version", "missing_count"],
            ascending=[False, True, True, True],
        )
        .reset_index(drop=True)
    )


def compute_held_out_generalization_analysis(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze RQ4: generalization to held-out two_burst_k{3,6,9,12} outage scenarios."""
    held = per_run_df[per_run_df["is_held_out"]].copy()
    clean_lookup = (
        per_run_df[per_run_df["scenario_id"] == "clean"].set_index("run_id")["mae"].to_dict()
    )
    held["clean_mae"] = [float(clean_lookup[str(r["run_id"])]) for _, r in held.iterrows()]
    held["rel_degradation_vs_clean_pct"] = [
        100.0 * (float(r["mae"]) - float(r["clean_mae"])) / float(r["clean_mae"])
        for _, r in held.iterrows()
    ]

    # Per-scenario held-out table.
    rows: list[dict[str, Any]] = []
    for (m_kind, arch, ver, sid, k), grp in held.groupby(
        ["model_kind", "architecture", "version", "scenario_id", "missing_count"], sort=False
    ):
        rows.append(
            {
                "model_kind": str(m_kind),
                "architecture": str(arch),
                "version": str(ver),
                "scenario_id": str(sid),
                "missing_count": int(k),
                "n_seeds": int(len(grp)),
                "mae_mean": float(grp["mae"].mean()),
                "mae_std": _sample_std(grp["mae"]),
                "rmse_mean": float(grp["rmse"].mean()),
                "rmse_std": _sample_std(grp["rmse"]),
                "rel_degradation_vs_clean_pct_mean": float(
                    grp["rel_degradation_vs_clean_pct"].mean()
                ),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["model_kind", "architecture", "version", "missing_count"],
            ascending=[False, True, True, True],
        )
        .reset_index(drop=True)
    )


def compute_baseline_comparison_table(
    per_run_df: pd.DataFrame,
    prod_training_df: pd.DataFrame,
    model_param_counts: dict[tuple[str, str], int],
) -> pd.DataFrame:
    """Build RQ5 unified comparison across neural models (V1, V4) and all conventional baselines."""
    macro_runs = summarize_run_macro_conditions(per_run_df)
    macro_agg = aggregate_macro_conditions(macro_runs)

    # Merge runtime / epochs from production_training_summary.csv.
    train_agg = prod_training_df.groupby(
        ["model_kind", "architecture", "version"], as_index=False
    ).agg(
        mean_train_runtime_sec=("runtime_sec", "mean"),
        total_train_runtime_sec=("runtime_sec", "sum"),
        mean_epochs=("epochs_completed", "mean"),
        best_val_mixed_mae_mean=("best_val_mixed_mae", "mean"),
    )
    eval_lat = per_run_df.groupby(["model_kind", "architecture", "version"], as_index=False).agg(
        mean_eval_batch_scenario_ms=("eval_runtime_ms", "mean")
    )

    merged = macro_agg.merge(train_agg, on=["model_kind", "architecture", "version"], how="left")
    merged = merged.merge(eval_lat, on=["model_kind", "architecture", "version"], how="left")
    merged["parameter_count"] = [
        model_param_counts.get((str(r["architecture"]), str(r["version"])), np.nan)
        for _, r in merged.iterrows()
    ]
    return merged.sort_values("all_21_mae_mean_mean").reset_index(drop=True)
