"""Scientific Plotly chart builders across TrafficGuard dashboard pages."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.config import ARCH_DISPLAY_NAMES, ARCH_PLOT_COLORS, PALETTE
from dashboard.theme import apply_plotly_layout


def plot_dataset_timeline_with_gaps(gap_df: pd.DataFrame) -> go.Figure:
    """Plot consolidated hourly traffic timeline preserving natural gaps (connectgaps=False)."""
    fig = go.Figure()
    color_map = {"train": PALETTE["teal"], "validation": PALETTE["blue"], "test": PALETTE["violet"]}
    for part in ("train", "validation", "test"):
        sub = gap_df[gap_df["partition"] == part]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["date_time"],
                y=sub["traffic_volume"],
                mode="lines",
                name=part.title(),
                line=dict(color=color_map[part], width=1.15),
                connectgaps=False,
            )
        )
    return apply_plotly_layout(
        fig,
        title="Hourly Traffic Volume Over Time (Natural Gaps Preserved — Never Interpolated)",
        xaxis_title="Timestamp (US Central Time)",
        yaxis_title="Traffic Volume (vehicles/hour)",
        height=400,
    )


def plot_hourly_and_weekday_profiles(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Build hourly diurnal boxplot/mean profile and weekday profile charts."""
    hr_agg = df.groupby(["hour", "is_weekend"], as_index=False).agg(
        mean_vol=("traffic_volume", "mean"), std_vol=("traffic_volume", "std")
    )
    fig_hr = go.Figure()
    for is_wknd, lbl, col in (
        (False, "Weekday", PALETTE["teal"]),
        (True, "Weekend", PALETTE["blue"]),
    ):
        sub = hr_agg[hr_agg["is_weekend"] == is_wknd].sort_values("hour")
        fig_hr.add_trace(
            go.Scatter(
                x=sub["hour"],
                y=sub["mean_vol"],
                mode="lines+markers",
                name=lbl,
                line=dict(color=col, width=2.4),
            )
        )
    apply_plotly_layout(
        fig_hr,
        title="Average Diurnal Traffic Profile (Weekday vs. Weekend)",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="Mean Traffic Volume (vehicles/hour)",
        height=360,
    )

    wk_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wk_agg = (
        df.groupby("weekday", as_index=False)
        .agg(mean_vol=("traffic_volume", "mean"), median_vol=("traffic_volume", "median"))
        .set_index("weekday")
        .reindex(wk_order)
        .reset_index()
    )
    fig_wk = go.Figure(
        data=[
            go.Bar(
                x=wk_agg["weekday"],
                y=wk_agg["mean_vol"],
                name="Mean",
                marker_color=PALETTE["teal"],
            ),
            go.Bar(
                x=wk_agg["weekday"],
                y=wk_agg["median_vol"],
                name="Median",
                marker_color=PALETTE["blue"],
            ),
        ]
    )
    fig_wk.update_layout(barmode="group")
    apply_plotly_layout(
        fig_wk,
        title="Traffic Volume by Day of Week",
        xaxis_title="Day of Week",
        yaxis_title="Traffic Volume (vehicles/hour)",
        height=360,
    )
    return fig_hr, fig_wk


def plot_volume_distribution_and_heatmap(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Build traffic-volume histogram and hour-by-weekday heatmap."""
    fig_hist = go.Figure(
        data=[
            go.Histogram(
                x=df["traffic_volume"],
                nbinsx=50,
                marker_color=PALETTE["teal"],
                opacity=0.88,
                name="Consolidated Observations",
            )
        ]
    )
    apply_plotly_layout(
        fig_hist,
        title="Traffic Volume Distribution (vehicles/hour)",
        xaxis_title="Traffic Volume (vehicles/hour)",
        yaxis_title="Count of Unique Hours",
        height=350,
    )

    wk_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    piv = df.pivot_table(
        index="weekday", columns="hour", values="traffic_volume", aggfunc="mean"
    ).reindex(wk_order)
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=piv.to_numpy(),
            x=[f"{h:02d}:00" for h in piv.columns],
            y=list(piv.index),
            colorscale="Teal",
            colorbar=dict(title="Mean v/h"),
        )
    )
    apply_plotly_layout(
        fig_hm,
        title="Mean Traffic Volume Heatmap (Weekday × Hour of Day)",
        xaxis_title="Hour of Day",
        yaxis_title="Weekday",
        height=350,
    )
    return fig_hist, fig_hm


def plot_missing_hours_by_year(missing_by_year: dict[str, int]) -> go.Figure:
    """Plot absent nominal hourly timestamps by calendar year from D2 audit report."""
    years = sorted(missing_by_year.keys())
    counts = [int(missing_by_year[y]) for y in years]
    fig = go.Figure(
        data=[
            go.Bar(
                x=years,
                y=counts,
                marker_color=PALETTE["amber"],
                text=counts,
                textposition="outside",
                name="Absent Nominal Hours",
            )
        ]
    )
    return apply_plotly_layout(
        fig,
        title="Absent Nominal Hourly Timestamps by Year (Naturally Absent — Not Confirmed Failures)",
        xaxis_title="Year",
        yaxis_title="Missing Hourly Slots",
        height=340,
    )


def plot_robustness_simulation_timeline(
    sim_bundle: dict[str, Any],
    predictions: list[dict[str, Any]],
    reveal_hidden: bool = False,
) -> go.Figure:
    """Build horizontally aligned 3-row chart: traffic + predictions, observation mask, and staleness."""
    ts_hist = list(sim_bundle["historical_timestamps"])
    ts_target = sim_bundle["target_timestamp"]
    obs_mask = sim_bundle["observation_mask"]
    corr_raw = sim_bundle["corrupted_traffic_raw"]
    imputed_raw = sim_bundle["imputed_traffic_raw"]
    clean_raw = sim_bundle["clean_traffic_raw"]
    raw_stale = sim_bundle["raw_staleness"]
    norm_stale = sim_bundle["normalized_staleness"]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.56, 0.20, 0.24],
        subplot_titles=(
            "Historical Traffic, Causal Imputation & Next-Hour Forecast (vehicles/hour)",
            "Observation Mask (1 = Genuine Observation, 0 = Missing / Outage)",
            "Staleness Feature (Hours Elapsed & Normalized by L=24)",
        ),
    )

    # Causally imputed line across 24h window
    fig.add_trace(
        go.Scatter(
            x=ts_hist,
            y=imputed_raw,
            mode="lines",
            name="Causally Imputed Input Sequence",
            line=dict(color=PALETTE["amber"], width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )

    # Actually available (unmasked) measurements only — preserve NaN breaks across missing slots.
    avail_y_gapped = [
        float(v) if int(m) == 1 else np.nan for v, m in zip(corr_raw, obs_mask, strict=True)
    ]
    fig.add_trace(
        go.Scatter(
            x=ts_hist,
            y=avail_y_gapped,
            mode="lines+markers",
            name="Available Observations (Mask=1)",
            line=dict(color=PALETTE["teal"], width=2.4),
            marker=dict(size=7, color=PALETTE["teal"]),
            connectgaps=False,
        ),
        row=1,
        col=1,
    )

    # Missing slot markers on x-axis + optional retrospective hidden ground-truth
    miss_x = [t for t, m in zip(ts_hist, obs_mask, strict=True) if m == 0]
    miss_imp_y = [float(v) for v, m in zip(imputed_raw, obs_mask, strict=True) if m == 0]
    if miss_x:
        fig.add_trace(
            go.Scatter(
                x=miss_x,
                y=miss_imp_y,
                mode="markers",
                name="Missing Slot (Causal Fill Used)",
                marker=dict(size=9, color=PALETTE["red"], symbol="x"),
            ),
            row=1,
            col=1,
        )
        if reveal_hidden:
            miss_clean_y = [float(v) for v, m in zip(clean_raw, obs_mask, strict=True) if m == 0]
            fig.add_trace(
                go.Scatter(
                    x=miss_x,
                    y=miss_clean_y,
                    mode="markers",
                    name="Hidden True Values (Retrospective Only)",
                    marker=dict(size=9, color="#CBD5E1", symbol="circle-open", line=dict(width=2)),
                ),
                row=1,
                col=1,
            )

    # Target actual value & model prediction(s) at target timestamp
    fig.add_trace(
        go.Scatter(
            x=[ts_target],
            y=[sim_bundle["target_raw"]],
            mode="markers",
            name="Actual Target (t)",
            marker=dict(size=12, color="#FFFFFF", symbol="star"),
        ),
        row=1,
        col=1,
    )
    pred_symbols = ["diamond", "square", "triangle-up", "cross"]
    for idx, p in enumerate(predictions):
        arch = str(p.get("architecture", "model"))
        ver = str(p.get("version", ""))
        lbl = f"Pred: {ARCH_DISPLAY_NAMES.get(arch, arch)} {ver}"
        fig.add_trace(
            go.Scatter(
                x=[ts_target],
                y=[float(p["predicted_raw"])],
                mode="markers",
                name=lbl,
                marker=dict(
                    size=11,
                    color=ARCH_PLOT_COLORS.get(arch, PALETTE["violet"]),
                    symbol=pred_symbols[idx % len(pred_symbols)],
                ),
            ),
            row=1,
            col=1,
        )

    # Observation mask bar
    mask_colors = [PALETTE["teal"] if int(m) == 1 else PALETTE["red"] for m in obs_mask]
    fig.add_trace(
        go.Bar(
            x=ts_hist,
            y=obs_mask.astype(int),
            name="Observation Mask",
            marker_color=mask_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Raw & normalized staleness trace
    fig.add_trace(
        go.Scatter(
            x=ts_hist,
            y=raw_stale.astype(int),
            mode="lines+markers",
            name="Raw Staleness (hours)",
            line=dict(color=PALETTE["red"], width=2.0),
            marker=dict(size=5),
            customdata=np.round(norm_stale, 3),
            hovertemplate="Raw Staleness: %{y}h<br>Normalized: %{customdata:.3f}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Highlight outage vertical separator before target
    if len(ts_hist) > 0:
        fig.add_shape(
            type="line",
            x0=ts_target,
            x1=ts_target,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(dash="dot", color=PALETTE["slate"], width=1.2),
        )

    apply_plotly_layout(fig, height=680)
    fig.update_yaxes(title_text="Vehicles / Hour", row=1, col=1)
    fig.update_yaxes(title_text="Mask", range=[-0.1, 1.25], tickvals=[0, 1], row=2, col=1)
    fig.update_yaxes(title_text="Hours", row=3, col=1)
    fig.update_xaxes(title_text="Timestamp (24h Historical Window + Target Hour t)", row=3, col=1)
    return fig


def plot_model_comparison_bars(df: pd.DataFrame, metric_col: str, std_col: str | None) -> go.Figure:
    """Plot clean vs outage vs held-out grouped bar comparison with optional SD error bars."""
    fig = go.Figure()
    df = df.copy()
    df["display_label"] = [
        f"{ARCH_DISPLAY_NAMES.get(str(a), str(a))} ({v})"
        for a, v in zip(df["architecture"], df["version"], strict=True)
    ]
    err_y = (
        dict(type="data", array=df[std_col].fillna(0.0).tolist(), visible=True)
        if std_col and std_col in df.columns
        else None
    )
    colors = [ARCH_PLOT_COLORS.get(str(a), PALETTE["teal"]) for a in df["architecture"]]
    fig.add_trace(
        go.Bar(
            x=df["display_label"],
            y=df[metric_col],
            error_y=err_y,
            marker_color=colors,
            name=metric_col,
        )
    )
    fig = apply_plotly_layout(
        fig,
        title=f"Model Comparison ({metric_col})",
        xaxis_title="Model Configuration",
        yaxis_title="Metric Value",
        height=450,
    )
    fig.update_layout(margin=dict(b=95))
    return fig


def plot_scenario_heatmap(agg_df: pd.DataFrame, metric_col: str = "mae_mean") -> go.Figure:
    """Plot scenario x model heatmap of aggregated test MAE/RMSE."""
    tmp = agg_df.copy()
    tmp["model_label"] = [
        f"{ARCH_DISPLAY_NAMES.get(str(a), str(a))} {v}"
        for a, v in zip(tmp["architecture"], tmp["version"], strict=True)
    ]
    piv = tmp.pivot(index="model_label", columns="scenario_id", values=metric_col)
    fig = go.Figure(
        data=go.Heatmap(
            z=piv.to_numpy(),
            x=list(piv.columns),
            y=list(piv.index),
            colorscale="Teal_r",
            colorbar=dict(title=metric_col),
        )
    )
    return apply_plotly_layout(
        fig,
        title=f"Scenario × Model Performance Matrix ({metric_col})",
        xaxis_title="Evaluation Scenario",
        yaxis_title="Model",
        height=480,
    )


def plot_severity_curves(sev_df: pd.DataFrame, selected_models: list[tuple[str, str]]) -> go.Figure:
    """Plot MAE vs missingness severity k in {0, 3, 6, 9, 12} (preserving non-monotonic patterns)."""
    fig = go.Figure()
    for arch, ver in selected_models:
        sub = sev_df[(sev_df["architecture"] == arch) & (sev_df["version"] == ver)].sort_values(
            "missing_count"
        )
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["missing_count"] / 24.0 * 100.0,
                y=sub["mae_mean"],
                mode="lines+markers",
                name=f"{ARCH_DISPLAY_NAMES.get(arch, arch)} {ver}",
                line=dict(
                    color=ARCH_PLOT_COLORS.get(arch, PALETTE["teal"]),
                    dash="solid" if ver in {"V3", "V4"} else "dash",
                    width=2.3,
                ),
            )
        )
    return apply_plotly_layout(
        fig,
        title="Forecasting MAE Across Missingness Severity Levels (12.5% to 50%)",
        xaxis_title="Missing Window Percentage (%)",
        yaxis_title="Mean Test MAE (vehicles/hour)",
        height=420,
    )


def plot_ablation_deltas(abl_df: pd.DataFrame, slice_name: str) -> go.Figure:
    """Plot paired seed-matched MAE transitions (negative = MAE reduction / improvement)."""
    sub = abl_df[abl_df["slice"] == slice_name]
    fig = go.Figure()
    trans_order = ["V1_to_V2", "V2_to_V3", "V3_to_V4", "V1_to_V4"]
    for arch in ("cnn", "lstm", "cnn_lstm"):
        a_df = (
            sub[sub["architecture"] == arch]
            .set_index("transition")
            .reindex(trans_order)
            .reset_index()
        )
        fig.add_trace(
            go.Bar(
                x=a_df["transition"],
                y=a_df["delta_mae_mean"],
                error_y=dict(
                    type="data", array=a_df["delta_mae_std"].fillna(0.0).tolist(), visible=True
                ),
                name=ARCH_DISPLAY_NAMES[arch],
                marker_color=ARCH_PLOT_COLORS[arch],
            )
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#FFFFFF", opacity=0.7)
    fig.update_layout(barmode="group")
    return apply_plotly_layout(
        fig,
        title=f"Paired Seed-Matched Ablation Δ MAE ({slice_name}; Negative = Better)",
        xaxis_title="Ablation Transition (to_version - from_version)",
        yaxis_title="Mean Δ MAE (vehicles/hour)",
        height=420,
    )


def plot_training_history_curves(
    hist_df: pd.DataFrame, run_label: str, best_epoch: int
) -> go.Figure:
    """Plot production epoch-wise training MSE and clean/mixed validation MAE."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Training Loss (Normalized MSE)", "Validation MAE (Vehicles / Hour)"),
    )
    epochs = hist_df["epoch"] + 1
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=hist_df["train_normalized_mse"],
            mode="lines+markers",
            name="Train MSE",
            line=dict(color=PALETTE["blue"]),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=hist_df["val_mixed_mae"],
            mode="lines+markers",
            name="Val Mixed MAE",
            line=dict(color=PALETTE["teal"], width=2.4),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=hist_df["val_clean_mae"],
            mode="lines+markers",
            name="Val Clean MAE",
            line=dict(color=PALETTE["violet"], dash="dash"),
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=int(best_epoch) + 1, line_dash="dot", line_color=PALETTE["amber"], row=1, col=2)
    apply_plotly_layout(
        fig,
        title=f"Production Training History — {run_label} (Best Epoch {best_epoch + 1})",
        height=380,
    )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="MSE (Normalized)", row=1, col=1)
    fig.update_yaxes(title_text="MAE (vehicles/hour)", row=1, col=2)
    return fig
