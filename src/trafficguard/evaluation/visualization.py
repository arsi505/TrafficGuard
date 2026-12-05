"""Publication-quality research figure generation for TrafficGuard Phase D7 (Groups A-H)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from trafficguard.data.eda import _configure_plot_style, _save_figure
from trafficguard.evaluation.result_store import load_run_predictions, load_test_shared_context
from trafficguard.training.experiment import to_project_relative
from trafficguard.utils.config import load_config, resolve_project_path

ARCH_LABELS = {
    "cnn": "1D-CNN",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
    "xgboost_standard": "XGBoost-Std (V1)",
    "xgboost_robust": "XGBoost-Rob (V4)",
    "persistence": "Persistence",
    "seasonal_average": "Seasonal Avg",
}

ARCH_COLORS = {
    "cnn": "#1f77b4",
    "lstm": "#ff7f0e",
    "cnn_lstm": "#2ca02c",
    "xgboost_standard": "#8c564b",
    "xgboost_robust": "#9467bd",
    "persistence": "#7f7f7f",
    "seasonal_average": "#bcbd22",
}


def _record_fig(
    registry: list[dict[str, Any]],
    fig_id: str,
    group: str,
    title: str,
    paths: dict[str, str],
    caption: str,
) -> None:
    """Append generated figure metadata for manifest & D8 dashboard index."""
    registry.append(
        {
            "figure_id": fig_id,
            "group": group,
            "title": title,
            "png_path": to_project_relative(Path(paths["png"])),
            "svg_path": to_project_relative(Path(paths["svg"])),
            "caption": caption,
        }
    )


def _plot_group_a_training_dynamics(
    prod_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group A: Training & validation convergence across neural architectures and V1-V4."""
    neural_prod = prod_df[prod_df["model_kind"] == "neural"]
    histories: list[pd.DataFrame] = []
    for _, row in neural_prod.iterrows():
        ckpt_dir = resolve_project_path(row["checkpoint_path"]).parent
        hist_csv = ckpt_dir / "history.csv"
        if hist_csv.is_file():
            df_h = pd.read_csv(hist_csv)
            df_h["architecture"] = row["architecture"]
            df_h["version"] = row["version"]
            df_h["seed"] = int(row["seed"])
            df_h["best_epoch"] = int(row["best_epoch"])
            histories.append(df_h)

    if not histories:
        raise FileNotFoundError("No neural training history.csv files found for Group A figures.")
    all_hist = pd.concat(histories, ignore_index=True)

    # A1: V4 validation_mixed_mae & train_loss across 3 architectures (all 3 seeds)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, arch in zip(axes, ("cnn", "lstm", "cnn_lstm"), strict=True):
        sub = all_hist[(all_hist["architecture"] == arch) & (all_hist["version"] == "V4")]
        for seed in sorted(sub["seed"].unique()):
            s_df = sub[sub["seed"] == seed].sort_values("epoch")
            ax.plot(
                s_df["epoch"] + 1,
                s_df["val_mixed_mae"],
                marker="o",
                markersize=3,
                linewidth=1.6,
                label=f"Seed {seed}",
            )
            b_ep = int(s_df["best_epoch"].iloc[0])
            b_row = s_df[s_df["epoch"] == b_ep]
            if not b_row.empty:
                ax.scatter(
                    [b_ep + 1], [b_row["val_mixed_mae"].iloc[0]], color="black", zorder=5, s=26
                )
        ax.set_title(f"{ARCH_LABELS[arch]} (V4)")
        ax.set_xlabel("Epoch")
        if arch == "cnn":
            ax.set_ylabel("Validation Mixed MAE (vehicles/h)")
        ax.legend(frameon=True, fontsize=8)
    fig.suptitle(
        "Group A1: V4 Validation Mixed MAE Trajectories Across Random Seeds", fontweight="bold"
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "A1_v4_validation_convergence")
    _record_fig(
        registry,
        "A1",
        "A_Training_Dynamics",
        "V4 Validation Mixed MAE Trajectories Across Random Seeds",
        paths,
        "Epoch-wise SharedValidationProtocol mixed-outage MAE for V4 models with selected best checkpoints marked.",
    )

    # A2: CNN-LSTM V1..V4 validation clean vs mixed MAE progression (mean over 3 seeds)
    sub_cl = all_hist[all_hist["architecture"] == "cnn_lstm"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharex=True)
    ver_palette = {"V1": "#d62728", "V2": "#ff7f0e", "V3": "#1f77b4", "V4": "#2ca02c"}
    for ver in ("V1", "V2", "V3", "V4"):
        v_df = (
            sub_cl[sub_cl["version"] == ver]
            .groupby("epoch", as_index=False)
            .agg(
                val_clean_mean=("val_clean_mae", "mean"),
                val_mixed_mean=("val_mixed_mae", "mean"),
            )
        )
        axes[0].plot(
            v_df["epoch"] + 1,
            v_df["val_clean_mean"],
            color=ver_palette[ver],
            linewidth=1.9,
            label=ver,
        )
        axes[1].plot(
            v_df["epoch"] + 1,
            v_df["val_mixed_mean"],
            color=ver_palette[ver],
            linewidth=1.9,
            label=ver,
        )
    axes[0].set_title("CNN-LSTM: Clean Validation MAE")
    axes[1].set_title("CNN-LSTM: Mixed-Outage Validation MAE")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE (vehicles/h)")
        ax.legend(frameon=True)
    fig.suptitle(
        "Group A2: Clean-Only Training (V1) vs Outage-Aware Training (V2-V4) on CNN-LSTM",
        fontweight="bold",
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "A2_cnn_lstm_v1_v4_clean_vs_mixed_val")
    _record_fig(
        registry,
        "A2",
        "A_Training_Dynamics",
        "CNN-LSTM V1-V4 Clean vs Mixed Validation Learning Curves",
        paths,
        "3-seed mean validation trajectories showing V1's clean accuracy vs severe mixed-outage gap compared to V2-V4.",
    )


def _plot_group_b_model_comparison(
    macro_agg_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group B: Clean/outage macro comparison and full V1-V4 heatmap."""
    neural_macro = macro_agg_df[macro_agg_df["model_kind"] == "neural"]

    # B1: Bar chart comparing V1 vs V4 across Clean, Primary Outages, Held-Out, Worst-Case
    sub = neural_macro[neural_macro["version"].isin(["V1", "V4"])].copy()
    sub["label"] = [
        f"{ARCH_LABELS[a]} {v}" for a, v in zip(sub["architecture"], sub["version"], strict=True)
    ]
    order_labels = ["1D-CNN V1", "1D-CNN V4", "LSTM V1", "LSTM V4", "CNN-LSTM V1", "CNN-LSTM V4"]
    sub = sub.set_index("label").loc[order_labels].reset_index()

    metrics = [
        ("clean_mae_mean", "clean_mae_std", "Clean"),
        ("primary_outage_mae_mean_mean", "primary_outage_mae_mean_std", "Primary Outages (16)"),
        ("held_out_mae_mean_mean", "held_out_mae_mean_std", "Held-Out Two-Burst (4)"),
        ("worst_mae_mean", "worst_mae_std", "Worst-Case Scenario"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    x = np.arange(len(sub))
    width = 0.2
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    for idx, (m_col, s_col, m_label) in enumerate(metrics):
        offset = (idx - 1.5) * width
        ax.bar(
            x + offset,
            sub[m_col],
            width=width,
            yerr=sub[s_col],
            capsize=3,
            color=colors[idx],
            label=m_label,
            alpha=0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"], rotation=15, ha="right")
    ax.set_ylabel("Test MAE (vehicles/h) — Mean ± 1 SD (3 seeds)")
    ax.set_title(
        "Group B1: Neural Architectures (V1 vs V4) Across Clean, Primary, Held-Out & Worst-Case Conditions"
    )
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "B1_architecture_v1_vs_v4_macro_comparison")
    _record_fig(
        registry,
        "B1",
        "B_Model_Comparison",
        "Neural Architectures (V1 vs V4) Across Condition Groups",
        paths,
        "Seed-averaged test MAE with sample SD (ddof=1) error bars across Clean, Primary Outages, Held-Out Two-Burst, and Worst-Case.",
    )

    # B2: Heatmap of MAE across 3 architectures x 4 versions on 4 key condition aggregates
    neural_rows = []
    for (arch, ver), grp in neural_macro.groupby(["architecture", "version"]):
        neural_rows.append(
            {
                "Model": ARCH_LABELS[str(arch)],
                "Version": str(ver),
                "Clean": float(grp["clean_mae_mean"].iloc[0]),
                "Primary Outages": float(grp["primary_outage_mae_mean_mean"].iloc[0]),
                "Held-Out Two-Burst": float(grp["held_out_mae_mean_mean"].iloc[0]),
                "Worst-Case": float(grp["worst_mae_mean"].iloc[0]),
            }
        )
    hm_df = pd.DataFrame(neural_rows).pivot(index="Model", columns="Version")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2))
    sns.heatmap(
        hm_df["Primary Outages"],
        annot=True,
        fmt=".1f",
        cmap="YlGnBu_r",
        ax=axes[0],
        cbar_kws={"label": "MAE (v/h)"},
    )
    axes[0].set_title("Primary Outages Mean MAE (16 scenarios)")
    sns.heatmap(
        hm_df["Held-Out Two-Burst"],
        annot=True,
        fmt=".1f",
        cmap="YlGnBu_r",
        ax=axes[1],
        cbar_kws={"label": "MAE (v/h)"},
    )
    axes[1].set_title("Held-Out Unseen Two-Burst Mean MAE (4 scenarios)")
    fig.suptitle(
        "Group B2: Experimental Grid Performance Matrix (Architecture × Version V1–V4)",
        fontweight="bold",
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "B2_architecture_version_heatmap")
    _record_fig(
        registry,
        "B2",
        "B_Model_Comparison",
        "Architecture x Version (V1-V4) Performance Heatmaps",
        paths,
        "Test MAE matrix over 3 architectures and 4 experimental versions for primary outages and held-out two-burst generalization.",
    )


def _plot_group_c_severity_and_position(
    severity_df: pd.DataFrame,
    position_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group C: Outage severity curves (k=0..12) and position effects (RQ3)."""
    neural_sev = severity_df[severity_df["model_kind"] == "neural"]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver, ls in (("V1", "--"), ("V4", "-")):
            sub = neural_sev[
                (neural_sev["architecture"] == arch) & (neural_sev["version"] == ver)
            ].sort_values("missing_count")
            ax.plot(
                sub["missing_count"],
                sub["mae_mean"],
                linestyle=ls,
                marker="o",
                linewidth=2.0 if ver == "V4" else 1.5,
                color=ARCH_COLORS[arch],
                label=f"{ARCH_LABELS[arch]} {ver}",
            )
            if ver == "V4":
                ax.fill_between(
                    sub["missing_count"],
                    sub["mae_mean"] - sub["mae_std"],
                    sub["mae_mean"] + sub["mae_std"],
                    color=ARCH_COLORS[arch],
                    alpha=0.14,
                )
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.set_xlabel("Missing Historical Observations in 24h Window (k)")
    ax.set_ylabel("Primary-Condition Mean Test MAE (vehicles/h)")
    ax.set_title("Group C1: Outage Severity Degradation Curves (V1 vs V4, Mean ± 1 SD for V4)")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "C1_severity_degradation_curves")
    _record_fig(
        registry,
        "C1",
        "C_Severity_And_Position",
        "Outage Severity Degradation Curves (k=0..12)",
        paths,
        "Mean test MAE across clean (k=0) and primary missingness durations (k=3, 6, 9, 12) comparing V1 vs V4.",
    )

    # C2: Outage Position comparison at k=6 and k=12 for V4 and V1 CNN-LSTM / LSTM / CNN
    v4_pos = position_df[
        (position_df["model_kind"] == "neural")
        & (position_df["version"] == "V4")
        & (position_df["missing_count"].isin([6, 12]))
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
    pat_order = ["early", "middle", "random", "recent", "two_burst"]
    for ax, k in zip(axes, (6, 12), strict=True):
        sub_k = v4_pos[v4_pos["missing_count"] == k]
        sns.barplot(
            data=sub_k,
            x="pattern",
            y="scenario_mae_mean",
            hue="architecture",
            order=pat_order,
            hue_order=["cnn", "lstm", "cnn_lstm"],
            palette=[ARCH_COLORS["cnn"], ARCH_COLORS["lstm"], ARCH_COLORS["cnn_lstm"]],
            ax=ax,
        )
        ax.set_title(f"Outage Severity k = {k} Missing Hours")
        ax.set_xlabel("Temporal Outage Pattern")
        ax.set_ylabel("Test MAE (vehicles/h)")
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            [ARCH_LABELS[a] for a in ("cnn", "lstm", "cnn_lstm")],
            title="Architecture",
            frameon=True,
        )
    fig.suptitle(
        "Group C2: Impact of Temporal Outage Position on V4 Test MAE (Early vs Middle vs Random vs Recent vs Two-Burst)",
        fontweight="bold",
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "C2_outage_position_impact_v4")
    _record_fig(
        registry,
        "C2",
        "C_Severity_And_Position",
        "Outage Position Impact Across Patterns (k=6 and k=12)",
        paths,
        "Comparison of V4 architectures across Early, Middle, Random, Recent, and held-out Two-Burst patterns.",
    )


def _plot_group_d_ablation(
    ablation_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group D: Paired seed-matched ablation steps V1->V2, V2->V3, V3->V4, V1->V4."""
    sub = ablation_df[
        ablation_df["slice"].isin(["primary_outages", "recent_k12", "held_out_two_burst"])
    ].copy()
    trans_order = ["V1_to_V2", "V2_to_V3", "V3_to_V4", "V1_to_V4"]
    trans_labels = {
        "V1_to_V2": "V1 -> V2\n(Mixed Train)",
        "V2_to_V3": "V2 -> V3\n(+Mask)",
        "V3_to_V4": "V3 -> V4\n(+Staleness)",
        "V1_to_V4": "V1 -> V4\n(Full Delta)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, slc, s_title in zip(
        axes,
        ("primary_outages", "recent_k12", "held_out_two_burst"),
        ("Primary Outages (16)", "Severe Recent (recent_k12)", "Held-Out Two-Burst (4)"),
        strict=True,
    ):
        s_df = sub[sub["slice"] == slc]
        sns.barplot(
            data=s_df,
            x="transition",
            y="delta_mae_mean",
            hue="architecture",
            order=trans_order,
            hue_order=["cnn", "lstm", "cnn_lstm"],
            palette=[ARCH_COLORS["cnn"], ARCH_COLORS["lstm"], ARCH_COLORS["cnn_lstm"]],
            ax=ax,
        )
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
        ax.set_xticks(range(len(trans_order)))
        ax.set_xticklabels([trans_labels[t] for t in trans_order], fontsize=8.5)
        ax.set_title(s_title)
        ax.set_xlabel("")
        ax.set_ylabel("Seed-Matched Δ MAE (vehicles/h; negative = better)")
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(
            handles, [ARCH_LABELS[a] for a in ("cnn", "lstm", "cnn_lstm")], frameon=True, fontsize=8
        )
    fig.suptitle(
        "Group D1: Incremental Paired Ablation Effects (Negative Δ MAE Indicates Improvement)",
        fontweight="bold",
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "D1_ablation_paired_deltas")
    _record_fig(
        registry,
        "D1",
        "D_Ablation",
        "Incremental Paired Ablation Deltas (V1->V2->V3->V4)",
        paths,
        "Seed-matched MAE changes attributable to mixed-outage training (V1->V2), mask indicator (V2->V3), staleness (V3->V4), and cumulative effect (V1->V4).",
    )


def _plot_group_e_held_out(
    held_out_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group E: Held-out unseen two-burst outage generalization curves."""
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    specs = [
        ("neural", "cnn_lstm", "V4", "CNN-LSTM V4", "-", "#2ca02c", 2.3),
        ("neural", "lstm", "V4", "LSTM V4", "-", "#ff7f0e", 2.1),
        ("neural", "cnn", "V4", "1D-CNN V4", "-", "#1f77b4", 2.1),
        ("neural", "cnn_lstm", "V1", "CNN-LSTM V1", "--", "#2ca02c", 1.5),
        ("baseline", "xgboost_robust", "V4", "XGBoost-Robust (V4)", "-.", "#9467bd", 1.8),
        ("baseline", "xgboost_standard", "V1", "XGBoost-Standard (V1)", ":", "#8c564b", 1.8),
    ]
    for m_kind, arch, ver, label, ls, col, lw in specs:
        sub = held_out_df[
            (held_out_df["model_kind"] == m_kind)
            & (held_out_df["architecture"] == arch)
            & (held_out_df["version"] == ver)
        ].sort_values("missing_count")
        if not sub.empty:
            ax.plot(
                sub["missing_count"],
                sub["mae_mean"],
                linestyle=ls,
                color=col,
                linewidth=lw,
                marker="o",
                label=label,
            )
    ax.set_xticks([3, 6, 9, 12])
    ax.set_xlabel("Unseen Two-Burst Total Missing Hours (k)")
    ax.set_ylabel("Test MAE (vehicles/h)")
    ax.set_title("Group E1: Generalization to Held-Out Unseen Two-Burst Outage Scenarios")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "E1_held_out_two_burst_generalization")
    _record_fig(
        registry,
        "E1",
        "E_Held_Out_Generalization",
        "Generalization Under Unseen Two-Burst Outage Patterns",
        paths,
        "Test MAE curves on two_burst_k{3,6,9,12} patterns completely excluded from training and validation.",
    )


def _plot_group_f_baselines_and_efficiency(
    baseline_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group F: Neural models vs conventional baselines & accuracy-efficiency Pareto."""
    keep_rows = [
        ("cnn_lstm", "V4", "CNN-LSTM V4"),
        ("lstm", "V4", "LSTM V4"),
        ("cnn", "V4", "1D-CNN V4"),
        ("xgboost_robust", "V4", "XGBoost-Robust (V4)"),
        ("cnn_lstm", "V1", "CNN-LSTM V1"),
        ("lstm", "V1", "LSTM V1"),
        ("cnn", "V1", "1D-CNN V1"),
        ("xgboost_standard", "V1", "XGBoost-Std (V1)"),
        ("persistence", "V1_mask_aware", "Persistence"),
        ("seasonal_average", "training_profiles", "Seasonal Avg"),
    ]
    rows = []
    for arch, ver, label in keep_rows:
        m = baseline_df[(baseline_df["architecture"] == arch) & (baseline_df["version"] == ver)]
        if not m.empty:
            r = m.iloc[0]
            rows.append(
                {
                    "Label": label,
                    "Clean": float(r["clean_mae_mean"]),
                    "Primary Outages": float(r["primary_outage_mae_mean_mean"]),
                    "Held-Out Two-Burst": float(r["held_out_mae_mean_mean"]),
                }
            )
    plot_df = pd.DataFrame(rows).melt(id_vars="Label", var_name="Condition", value_name="MAE")
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    sns.barplot(
        data=plot_df,
        x="Label",
        y="MAE",
        hue="Condition",
        ax=ax,
        palette=["#4c72b0", "#dd8452", "#55a868"],
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=22, ha="right")
    ax.set_ylabel("Test MAE (vehicles/h)")
    ax.set_xlabel("")
    ax.set_title(
        "Group F1: TrafficGuard Neural Models vs Conventional Baselines Across Condition Regimes"
    )
    ax.legend(frameon=True)
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "F1_baseline_comparison")
    _record_fig(
        registry,
        "F1",
        "F_Baselines_And_Efficiency",
        "Neural Models vs Conventional Baselines",
        paths,
        "Side-by-side MAE comparison against Persistence, Seasonal Average, and Standard/Robust XGBoost.",
    )

    # F2: Accuracy vs Latency & Artifact Size Pareto on CPU
    cpu_b = bench_df[bench_df["device"] == "cpu"].copy()
    name_to_macro = {
        "cnn_V4": ("cnn", "V4"),
        "lstm_V4": ("lstm", "V4"),
        "cnn_lstm_V4": ("cnn_lstm", "V4"),
        "xgboost_standard_V1": ("xgboost_standard", "V1"),
        "xgboost_robust_V4": ("xgboost_robust", "V4"),
        "persistence": ("persistence", "V1_mask_aware"),
        "seasonal_average": ("seasonal_average", "training_profiles"),
    }
    pareto_rows = []
    for _, b_row in cpu_b.iterrows():
        key = name_to_macro.get(str(b_row["model_name"]))
        if key is None:
            continue
        m = baseline_df[
            (baseline_df["architecture"] == key[0]) & (baseline_df["version"] == key[1])
        ]
        if m.empty:
            continue
        pareto_rows.append(
            {
                "model_name": str(b_row["model_name"]),
                "overall_mae": float(m["all_21_mae_mean_mean"].iloc[0]),
                "cpu_batch128_ms": float(b_row["pure_batch128_ms"]),
                "artifact_size_kb": float(b_row["artifact_size_kb"]),
            }
        )
    p_df = pd.DataFrame(pareto_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for _, r in p_df.iterrows():
        axes[0].scatter(r["cpu_batch128_ms"], r["overall_mae"], s=85)
        axes[0].annotate(
            r["model_name"],
            (r["cpu_batch128_ms"], r["overall_mae"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
        )
        axes[1].scatter(r["artifact_size_kb"], r["overall_mae"], s=85)
        axes[1].annotate(
            r["model_name"],
            (r["artifact_size_kb"], r["overall_mae"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[0].set_title("Accuracy vs CPU Inference Latency (Batch=128)")
    axes[0].set_xlabel("Pure Batch-128 CPU Inference Time (ms)")
    axes[0].set_ylabel("21-Scenario Mean Test MAE (vehicles/h)")
    axes[1].set_title("Accuracy vs Saved Model Artifact Size")
    axes[1].set_xlabel("Model Artifact Size (KB)")
    axes[1].set_ylabel("21-Scenario Mean Test MAE (vehicles/h)")
    fig.suptitle(
        "Group F2: Forecasting Accuracy vs Computational Cost Trade-Off", fontweight="bold"
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "F2_accuracy_efficiency_pareto")
    _record_fig(
        registry,
        "F2",
        "F_Baselines_And_Efficiency",
        "Accuracy vs Latency and Artifact Size Pareto",
        paths,
        "CPU batch-128 latency and model footprint versus 21-scenario average test MAE.",
    )


def _plot_group_g_case_studies(
    per_run_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
    config_path: str | Path,
) -> None:
    """Group G: Test-set time-series forecast comparison on representative outage windows."""
    cfg = load_config(config_path)
    p_dir = resolve_project_path(cfg["paths"]["predictions"])
    shared = load_test_shared_context(predictions_dir=p_dir, config_path=config_path)
    y_true = shared["y_true_raw"]
    ts = pd.DatetimeIndex(shared["target_timestamps"])

    # Pick a clean 120-hour (5-day) contiguous segment around mid-test (indices 1000..1120)
    slc = slice(1000, 1120)
    cl_v4_id = str(
        per_run_df[
            (per_run_df["architecture"] == "cnn_lstm")
            & (per_run_df["version"] == "V4")
            & (per_run_df["seed"] == 42)
        ]["run_id"].iloc[0]
    )
    cl_v1_id = str(
        per_run_df[
            (per_run_df["architecture"] == "cnn_lstm")
            & (per_run_df["version"] == "V1")
            & (per_run_df["seed"] == 42)
        ]["run_id"].iloc[0]
    )

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), sharex=True)
    for ax, sid, title in zip(
        axes,
        ("clean", "recent_k12", "two_burst_k12"),
        (
            "Clean Observations (k = 0)",
            "Severe Recent Outage (recent_k12: last 12h missing before target)",
            "Held-Out Unseen Outage (two_burst_k12)",
        ),
        strict=True,
    ):
        pred_v4 = load_run_predictions(cl_v4_id, sid, predictions_dir=p_dir)["y_pred_raw"][slc]
        pred_v1 = load_run_predictions(cl_v1_id, sid, predictions_dir=p_dir)["y_pred_raw"][slc]
        pred_pers = load_run_predictions("baseline_persistence", sid, predictions_dir=p_dir)[
            "y_pred_raw"
        ][slc]

        ax.plot(ts[slc], y_true[slc], color="black", linewidth=2.0, label="Ground Truth")
        ax.plot(ts[slc], pred_v4, color="#2ca02c", linewidth=1.7, label="CNN-LSTM V4 (Seed 42)")
        ax.plot(
            ts[slc],
            pred_v1,
            color="#d62728",
            linestyle="--",
            linewidth=1.4,
            label="CNN-LSTM V1 (Seed 42)",
        )
        ax.plot(
            ts[slc], pred_pers, color="#7f7f7f", linestyle=":", linewidth=1.4, label="Persistence"
        )
        ax.set_title(title)
        ax.set_ylabel("Vehicles / Hour")
        ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=8.5)
    axes[-1].set_xlabel("Test Target Timestamp (Contiguous 5-Day Span)")
    fig.suptitle(
        "Group G1: Test Forecast Trajectory Case Studies Under Clean & Severe Outage Regimes",
        fontweight="bold",
    )
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "G1_forecast_case_studies")
    _record_fig(
        registry,
        "G1",
        "G_Case_Studies",
        "Time-Series Test Forecast Case Studies",
        paths,
        "Comparison of ground-truth traffic against Persistence, CNN-LSTM V1, and CNN-LSTM V4 over 120 consecutive test hours.",
    )


def _plot_group_h_error_analysis(
    error_df: pd.DataFrame,
    fig_dir: Path,
    registry: list[dict[str, Any]],
) -> None:
    """Group H: Hour-of-day and temporal regime error analysis."""
    hr_df = error_df[
        (error_df["segment_type"] == "hour_of_day")
        & (
            error_df["model_label"].isin(
                ["cnn_lstm_V1_seed42", "cnn_lstm_V4_seed42", "xgboost_robust_seed42"]
            )
        )
        & (error_df["scenario_id"].isin(["clean", "recent_k12"]))
    ].copy()
    hr_df["hour_num"] = hr_df["segment_value"].str.slice(0, 2).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    styles = {
        "cnn_lstm_V4_seed42": ("CNN-LSTM V4", "#2ca02c", "-"),
        "cnn_lstm_V1_seed42": ("CNN-LSTM V1", "#d62728", "--"),
        "xgboost_robust_seed42": ("XGBoost-Robust", "#9467bd", "-."),
    }
    for ax, sid, stitle in zip(
        axes,
        ("clean", "recent_k12"),
        ("Clean Observations", "Recent 12h Outage (recent_k12)"),
        strict=True,
    ):
        s_df = hr_df[hr_df["scenario_id"] == sid]
        for m_lbl, (d_lbl, col, ls) in styles.items():
            sub = s_df[s_df["model_label"] == m_lbl].sort_values("hour_num")
            ax.plot(
                sub["hour_num"],
                sub["mae"],
                color=col,
                linestyle=ls,
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                label=d_lbl,
            )
        ax.set_xticks(range(0, 24, 3))
        ax.set_title(stitle)
        ax.set_xlabel("Target Hour of Day")
        ax.set_ylabel("Test MAE (vehicles/h)")
        ax.legend(frameon=True)
    fig.suptitle("Group H1: Diurnal Error Breakdown by Hour-of-Day (Seed 42)", fontweight="bold")
    fig.tight_layout()
    paths = _save_figure(fig, fig_dir, "H1_hourly_error_profile")
    _record_fig(
        registry,
        "H1",
        "H_Error_Analysis",
        "Hourly Test Error Profile (Clean vs recent_k12)",
        paths,
        "Diurnal MAE distribution showing commute-peak error amplification under V1 compared to reliability-aware V4.",
    )


def generate_all_research_figures(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Generate all Phase D7 research figures (Groups A-H) and write figure_manifest.json."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    fig_dir = resolve_project_path(cfg["paths"]["figures"]) / "experiments"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    prod_df = pd.read_csv(metrics_dir / "production_training_summary.csv")
    per_run_df = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    agg_df = pd.read_csv(metrics_dir / "test_metrics_aggregated.csv")
    macro_agg_df = pd.read_csv(metrics_dir / "test_macro_summary.csv")
    severity_df = pd.read_csv(metrics_dir / "severity_analysis.csv")
    position_df = pd.read_csv(metrics_dir / "outage_position_analysis.csv")
    ablation_df = pd.read_csv(metrics_dir / "ablation_results.csv")
    held_out_df = pd.read_csv(metrics_dir / "held_out_generalization.csv")
    baseline_df = pd.read_csv(metrics_dir / "baseline_comparison.csv")
    error_df = pd.read_csv(metrics_dir / "error_analysis.csv")
    bench_df = pd.read_csv(metrics_dir / "trained_model_benchmark.csv")

    registry: list[dict[str, Any]] = []
    _plot_group_a_training_dynamics(prod_df, fig_dir, registry)
    _plot_group_b_model_comparison(macro_agg_df, agg_df, fig_dir, registry)
    _plot_group_c_severity_and_position(severity_df, position_df, fig_dir, registry)
    _plot_group_d_ablation(ablation_df, fig_dir, registry)
    _plot_group_e_held_out(held_out_df, fig_dir, registry)
    _plot_group_f_baselines_and_efficiency(baseline_df, bench_df, fig_dir, registry)
    _plot_group_g_case_studies(per_run_df, fig_dir, registry, config_path=config_path)
    _plot_group_h_error_analysis(error_df, fig_dir, registry)

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "figure_count": len(registry),
        "figures_dir": to_project_relative(fig_dir),
        "figures": registry,
    }
    manifest_path = metrics_dir / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
