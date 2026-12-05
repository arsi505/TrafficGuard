"""Statistical aggregation of test metrics across random seeds and condition groups."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _sample_std(series: pd.Series) -> float:
    """Compute sample standard deviation (ddof=1), returning NaN for single-run baselines."""
    vals = series.dropna().to_numpy(dtype=np.float64)
    if len(vals) <= 1:
        return float("nan")
    return float(np.std(vals, ddof=1))


def aggregate_test_metrics(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 924 per-run scenario metrics across random seeds (mean, ddof=1 SD, median, min/max)."""
    required = {
        "run_id",
        "model_kind",
        "architecture",
        "version",
        "seed",
        "scenario_id",
        "pattern",
        "missing_count",
        "is_held_out",
        "mae",
        "rmse",
        "signed_mean_error",
        "negative_prediction_pct",
    }
    missing = required - set(per_run_df.columns)
    if missing:
        raise ValueError(f"per_run_df is missing required columns: {sorted(missing)}")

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
    for key, grp in per_run_df.groupby(group_cols, sort=False):
        m_kind, arch, ver, sid, pat, miss_cnt, is_held = key
        maes = grp["mae"].to_numpy(dtype=np.float64)
        rmses = grp["rmse"].to_numpy(dtype=np.float64)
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
                "mae_mean": float(np.mean(maes)),
                "mae_std": _sample_std(grp["mae"]),
                "mae_median": float(np.median(maes)),
                "mae_min": float(np.min(maes)),
                "mae_max": float(np.max(maes)),
                "rmse_mean": float(np.mean(rmses)),
                "rmse_std": _sample_std(grp["rmse"]),
                "rmse_median": float(np.median(rmses)),
                "rmse_min": float(np.min(rmses)),
                "rmse_max": float(np.max(rmses)),
                "signed_mean_error_mean": float(grp["signed_mean_error"].mean()),
                "negative_prediction_pct_mean": float(grp["negative_prediction_pct"].mean()),
            }
        )

    out_df = pd.DataFrame(rows)
    return out_df.sort_values(
        ["model_kind", "architecture", "version", "is_held_out", "pattern", "missing_count"],
        ascending=[False, True, True, True, True, True],
    ).reset_index(drop=True)


def summarize_run_macro_conditions(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-run summary metrics over clean, primary outages, held-out, and worst-case."""
    rows: list[dict[str, Any]] = []
    meta_cols = ["model_kind", "architecture", "version", "seed"]

    for run_id, grp in per_run_df.groupby("run_id", sort=False):
        head = grp.iloc[0]
        clean_row = grp[grp["scenario_id"] == "clean"]
        if len(clean_row) != 1:
            raise ValueError(f"Expected exactly 1 clean row for run_id={run_id}.")
        clean_mae = float(clean_row["mae"].iloc[0])
        clean_rmse = float(clean_row["rmse"].iloc[0])

        prim_out = grp[(~grp["is_held_out"]) & (grp["scenario_id"] != "clean")]
        prim_all = grp[~grp["is_held_out"]]
        held_out = grp[grp["is_held_out"]]
        worst_idx = grp["mae"].idxmax()
        worst_row = grp.loc[worst_idx]

        rows.append(
            {
                "run_id": str(run_id),
                **{c: head[c] for c in meta_cols},
                "clean_mae": clean_mae,
                "clean_rmse": clean_rmse,
                "primary_outage_mae_mean": float(prim_out["mae"].mean()),
                "primary_outage_rmse_mean": float(prim_out["rmse"].mean()),
                "primary_all_mae_mean": float(prim_all["mae"].mean()),
                "held_out_mae_mean": float(held_out["mae"].mean()),
                "held_out_rmse_mean": float(held_out["rmse"].mean()),
                "all_21_mae_mean": float(grp["mae"].mean()),
                "all_21_rmse_mean": float(grp["rmse"].mean()),
                "worst_scenario_id": str(worst_row["scenario_id"]),
                "worst_mae": float(worst_row["mae"]),
                "worst_rmse": float(worst_row["rmse"]),
            }
        )
    return pd.DataFrame(rows)


def aggregate_macro_conditions(macro_per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate macro-condition metrics across seeds per model family & version."""
    group_cols = ["model_kind", "architecture", "version"]
    metric_cols = [
        "clean_mae",
        "clean_rmse",
        "primary_outage_mae_mean",
        "primary_outage_rmse_mean",
        "primary_all_mae_mean",
        "held_out_mae_mean",
        "held_out_rmse_mean",
        "all_21_mae_mean",
        "all_21_rmse_mean",
        "worst_mae",
    ]
    rows: list[dict[str, Any]] = []
    for (m_kind, arch, ver), grp in macro_per_run_df.groupby(group_cols, sort=False):
        rec: dict[str, Any] = {
            "model_kind": str(m_kind),
            "architecture": str(arch),
            "version": str(ver),
            "n_seeds": int(len(grp)),
            "worst_scenarios": ",".join(sorted(set(grp["worst_scenario_id"].astype(str)))),
        }
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            rec[f"{col}_mean"] = float(np.mean(vals))
            rec[f"{col}_std"] = _sample_std(grp[col])
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("all_21_mae_mean_mean").reset_index(drop=True)
