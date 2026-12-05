"""Paired seed-matched ablation analysis across V1 -> V2 -> V3 -> V4 (RQ2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ABLATION_TRANSITIONS: tuple[tuple[str, str, str], ...] = (
    ("V1", "V2", "mixed_outage_training_effect"),
    ("V2", "V3", "observation_mask_effect"),
    ("V3", "V4", "staleness_feature_effect"),
    ("V1", "V4", "total_reliability_aware_effect"),
)


def compute_ablation_analysis(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired seed-matched deltas and win counts for V1->V2->V3->V4 per architecture."""
    neural = per_run_df[per_run_df["model_kind"] == "neural"].copy()

    # Define 5 exact evaluation slices per (architecture, version, seed).
    slice_defs: dict[str, pd.Series] = {
        "clean": neural["scenario_id"] == "clean",
        "primary_outages": (~neural["is_held_out"]) & (neural["scenario_id"] != "clean"),
        "recent_k12": neural["scenario_id"] == "recent_k12",
        "held_out_two_burst": neural["is_held_out"],
        "all_21_scenarios": pd.Series(True, index=neural.index),
    }

    rows: list[dict[str, Any]] = []
    for slice_name, mask in slice_defs.items():
        sub = neural[mask]
        seed_agg = sub.groupby(["architecture", "version", "seed"], as_index=False).agg(
            mae=("mae", "mean"), rmse=("rmse", "mean")
        )
        for arch in sorted(seed_agg["architecture"].unique()):
            arch_df = seed_agg[seed_agg["architecture"] == arch]
            pivot_mae = arch_df.pivot(index="seed", columns="version", values="mae")
            pivot_rmse = arch_df.pivot(index="seed", columns="version", values="rmse")

            for from_ver, to_ver, effect_name in ABLATION_TRANSITIONS:
                if from_ver not in pivot_mae.columns or to_ver not in pivot_mae.columns:
                    continue
                delta_mae = pivot_mae[to_ver] - pivot_mae[from_ver]
                delta_rmse = pivot_rmse[to_ver] - pivot_rmse[from_ver]
                rel_change_pct = (delta_mae / pivot_mae[from_ver]) * 100.0
                wins = int((delta_mae < 0.0).sum())
                n_seeds = int(len(delta_mae))

                rows.append(
                    {
                        "slice": slice_name,
                        "architecture": str(arch),
                        "transition": f"{from_ver}_to_{to_ver}",
                        "effect_name": effect_name,
                        "from_version": from_ver,
                        "to_version": to_ver,
                        "n_seeds": n_seeds,
                        "from_mae_mean": float(pivot_mae[from_ver].mean()),
                        "to_mae_mean": float(pivot_mae[to_ver].mean()),
                        "delta_mae_mean": float(delta_mae.mean()),
                        "delta_mae_std": float(np.std(delta_mae.to_numpy(), ddof=1))
                        if n_seeds > 1
                        else float("nan"),
                        "relative_change_pct_mean": float(rel_change_pct.mean()),
                        "delta_rmse_mean": float(delta_rmse.mean()),
                        "seed_wins_for_to_version": wins,
                        "improved_all_seeds": wins == n_seeds,
                    }
                )

    return (
        pd.DataFrame(rows)
        .sort_values(["slice", "architecture", "transition"])
        .reset_index(drop=True)
    )
