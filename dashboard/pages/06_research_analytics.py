"""Page 6 — Research Analytics (Tabs A-F)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from dashboard.components.charts import (
    plot_ablation_deltas,
    plot_severity_curves,
    plot_training_history_curves,
)
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import render_page_header, render_section_header
from dashboard.components.status_panels import check_required_artifacts, render_presentation_banner
from dashboard.config import ARCH_DISPLAY_NAMES, ARCH_PLOT_COLORS
from dashboard.services.export_service import export_dataframe_csv_bytes
from dashboard.services.model_service import load_production_run_history
from dashboard.services.research_service import load_d7_metric_table, load_research_findings
from dashboard.theme import apply_plotly_layout


def render() -> None:
    """Render Page 6 — Research Analytics."""
    render_page_header(
        title="Research Analytics — Deep Dive (RQ1–RQ5 & Training Dynamics)",
        subtitle="Paired ablations, outage placement, missingness severity, held-out two-burst generalization, subgroup errors, and D7 training trajectories",
        badge_text="Verified D7 Evidence Only • Authentic Positive & Null Findings",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(
        [
            "D7 Test Metrics Per Run CSV",
            "D7 Ablation Results CSV",
            "D7 Research Findings JSON",
        ]
    )
    if not ok:
        return

    res = load_research_findings()
    ablation_df = load_d7_metric_table("ablation_results.csv")
    pos_df = load_d7_metric_table("outage_position_analysis.csv")
    sev_df = load_d7_metric_table("severity_analysis.csv")
    held_df = load_d7_metric_table("held_out_generalization.csv")
    error_df = load_d7_metric_table("error_analysis.csv")
    prod_train_df = load_d7_metric_table("production_training_summary.csv")
    base_comp_df = load_d7_metric_table("baseline_comparison.csv")

    tab_a, tab_b, tab_c, tab_d, tab_e, tab_f = st.tabs(
        [
            "A. Ablation Study",
            "B. Outage Placement",
            "C. Missingness Severity",
            "D. Held-Out Generalization",
            "E. Error Analysis",
            "F. Training Behavior",
        ]
    )

    with tab_a:
        render_section_header("Seed-Matched Paired Ablation Analysis (V1 → V2 → V3 → V4)")
        st.markdown(
            "**Sign Convention:** `Δ MAE = MAE(to_version) − MAE(from_version)` computed per matched seed `[42, 123, 2026]`. "
            "**Negative Δ MAE indicates accuracy improvement.** Sample SD uses `ddof=1`."
        )
        slice_choice = st.selectbox(
            "Evaluation Slice",
            options=[
                "primary_outages",
                "all_21_scenarios",
                "recent_k12",
                "held_out_two_burst",
                "clean",
            ],
            index=0,
        )
        st.plotly_chart(plot_ablation_deltas(ablation_df, slice_choice), use_container_width=True)
        sub_abl = ablation_df[ablation_df["slice"] == slice_choice].copy()
        sub_abl["architecture"] = sub_abl["architecture"].map(
            lambda a: ARCH_DISPLAY_NAMES.get(a, a)
        )
        render_formatted_table(sub_abl, precision=2)
        st.info(
            "**Clean vs. Corrupted Trade-Off Note:** Mixed training (`V1→V2`) and mask awareness (`V2→V3`) deliver consistent `3/3` seed gains on outages. "
            "Normalized staleness (`V3→V4`) helps `LSTM` (`-3.23` primary outages, `-6.35` held-out, `2/3` seeds) while showing slightly higher MAE than `V3` on `1D-CNN` and `CNN-LSTM`."
        )

    with tab_b:
        render_section_header("Outage Position Comparison at Equal Missingness Counts (RQ3)")
        k_pos = int(st.selectbox("Select Missing Hours (k)", [3, 6, 9, 12], index=3))
        ver_pos = st.selectbox(
            "Select Experimental Version", ["V1", "V2", "V3", "V4"], index=2, key="pos_ver"
        )
        sub_pos = pos_df[
            (pos_df["model_kind"] == "neural")
            & (pos_df["version"] == ver_pos)
            & (pos_df["missing_count"] == k_pos)
            & (pos_df["pattern"].isin(["early", "middle", "random", "recent"]))
        ].copy()
        sub_pos["arch_label"] = sub_pos["architecture"].map(lambda a: ARCH_DISPLAY_NAMES.get(a, a))
        fig_pos = px.bar(
            sub_pos,
            x="pattern",
            y="scenario_mae_mean",
            error_y="scenario_mae_std",
            color="arch_label",
            barmode="group",
            category_orders={"pattern": ["early", "middle", "random", "recent"]},
            color_discrete_map={
                "1D-CNN": ARCH_PLOT_COLORS["cnn"],
                "LSTM": ARCH_PLOT_COLORS["lstm"],
                "CNN-LSTM": ARCH_PLOT_COLORS["cnn_lstm"],
            },
        )
        apply_plotly_layout(
            fig_pos,
            title=f"Early vs. Middle vs. Random vs. Recent Outages at k={k_pos}h ({ver_pos})",
            xaxis_title="Temporal Outage Placement",
            yaxis_title="Test MAE (vehicles/hour)",
            height=420,
        )
        st.plotly_chart(fig_pos, use_container_width=True)
        render_formatted_table(
            sub_pos[
                [
                    "architecture",
                    "version",
                    "pattern",
                    "missing_count",
                    "clean_mae_mean",
                    "scenario_mae_mean",
                    "scenario_mae_std",
                    "relative_degradation_pct_mean",
                ]
            ],
            precision=2,
        )

    with tab_c:
        render_section_header(
            "Missingness Severity Curves: 12.5% (3h), 25% (6h), 37.5% (9h), 50% (12h)"
        )
        model_pairs = [
            ("cnn", "V3"),
            ("cnn", "V4"),
            ("lstm", "V3"),
            ("lstm", "V4"),
            ("cnn_lstm", "V3"),
            ("cnn_lstm", "V4"),
            ("cnn_lstm", "V1"),
            ("xgboost_robust", "V4"),
            ("xgboost_standard", "V1"),
        ]
        st.plotly_chart(plot_severity_curves(sev_df, model_pairs), use_container_width=True)
        render_formatted_table(
            sev_df[sev_df["missing_count"].isin([0, 3, 6, 9, 12])][
                [
                    "model_kind",
                    "architecture",
                    "version",
                    "missing_count",
                    "mae_mean",
                    "mae_std",
                    "delta_vs_clean_mae_mean",
                    "rel_degradation_pct_mean",
                    "mae_slope_per_missing_hr",
                ]
            ],
            precision=2,
            height=360,
        )

    with tab_d:
        render_section_header("Held-Out Unseen Two-Burst Generalization (RQ4)")
        # Programmatic verification directly from loaded artifacts!
        held_summary = base_comp_df.sort_values("held_out_mae_mean_mean")
        best_overall_held = held_summary.iloc[0]
        best_neural_held = held_summary[held_summary["model_kind"] == "neural"].iloc[0]

        st.success(
            f"**Artifact-Verified Held-Out Findings:**  \n"
            f"- **Strongest Neural Configuration on Unseen Two-Burst:** **`{ARCH_DISPLAY_NAMES.get(best_neural_held['architecture'], best_neural_held['architecture'])} {best_neural_held['version']}`** "
            f"(`{best_neural_held['held_out_mae_mean_mean']:.2f} ± {best_neural_held['held_out_mae_mean_std']:.2f}` MAE across `two_burst_k{{3,6,9,12}}`).  \n"
            f"- **Strongest Method Overall on Unseen Two-Burst:** **`{ARCH_DISPLAY_NAMES.get(best_overall_held['architecture'], best_overall_held['architecture'])} ({best_overall_held['version']})`** "
            f"(`{best_overall_held['held_out_mae_mean_mean']:.2f} ± {best_overall_held['held_out_mae_mean_std']:.2f}` MAE)."
        )

        held_sub = held_df[
            held_df["architecture"].isin(
                ["cnn", "lstm", "cnn_lstm", "xgboost_robust", "xgboost_standard"]
            )
            & held_df["version"].isin(["V1", "V3", "V4"])
        ].copy()
        held_sub["label"] = [
            f"{ARCH_DISPLAY_NAMES.get(a, a)} {v}"
            for a, v in zip(held_sub["architecture"], held_sub["version"], strict=True)
        ]
        fig_h = px.line(
            held_sub,
            x="missing_count",
            y="mae_mean",
            color="label",
            markers=True,
        )
        apply_plotly_layout(
            fig_h,
            title="Held-Out Two-Burst Generalization Curves (Never Seen During Training or Validation)",
            xaxis_title="Total Unseen Missing Hours (k)",
            yaxis_title="Test MAE (vehicles/hour)",
            height=420,
        )
        st.plotly_chart(fig_h, use_container_width=True)
        render_formatted_table(held_df, precision=2, height=340)

    with tab_e:
        render_section_header("Subgroup Error Analysis & Worst-Window Case Studies")
        st.caption(res["findings"]["statistical_comparisons"]["autocorrelation_note"])

        scen_err = st.selectbox(
            "Profile Scenario", ["clean", "recent_k6", "recent_k12", "two_burst_k12"], index=2
        )
        hr_err = error_df[
            (error_df["segment_type"] == "hour_of_day")
            & (error_df["scenario_id"] == scen_err)
            & (
                error_df["model_label"].isin(
                    [
                        "cnn_V3_seed42",
                        "cnn_lstm_V4_seed42",
                        "cnn_lstm_V1_seed42",
                        "xgboost_robust_seed42",
                        "lstm_V4_seed42",
                    ]
                )
            )
        ].copy()
        # Note: error_analysis.csv archived seed-42 V1, V4 neural & baselines (not V3). Check dynamically!
        if hr_err.empty:
            st.warning("No hourly breakdown records found.")
        else:
            hr_err["hour"] = hr_err["segment_value"].str.slice(0, 2).astype(int)
            fig_hr_err = px.line(hr_err, x="hour", y="mae", color="model_label", markers=True)
            apply_plotly_layout(
                fig_hr_err,
                title=f"Diurnal Error Profile by Hour of Day ({scen_err}, Seed 42)",
                xaxis_title="Target Hour of Day",
                yaxis_title="Test MAE (vehicles/hour)",
                height=390,
            )
            st.plotly_chart(fig_hr_err, use_container_width=True)

        reg_err = error_df[
            (error_df["segment_type"] == "regime") & (error_df["scenario_id"] == scen_err)
        ]
        st.markdown(
            f"**Temporal Regimes & Stride-24 Non-Overlapping Sensitivity (`{scen_err}`, Exact Sample Counts Shown)**"
        )
        render_formatted_table(
            reg_err[
                ["model_label", "segment_value", "sample_count", "mae", "rmse", "p90_abs_error"]
            ],
            precision=2,
            height=300,
        )

        with st.expander(
            "Documented Worst Predicted Windows (CNN-LSTM V4 Seed 42)", expanded=False
        ):
            worst_cases = res["findings"]["statistical_comparisons"][
                "worst_windows_cnn_lstm_v4_seed42"
            ]
            for sc_key, items in worst_cases.items():
                st.markdown(f"**{sc_key}**")
                render_formatted_table(pd.DataFrame(items), precision=2)

    with tab_f:
        render_section_header("D7 Production Training Histories (Separated from D6 Pilots)")
        neural_prod = prod_train_df[prod_train_df["model_kind"] == "neural"].copy()
        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            t_arch = st.selectbox(
                "Architecture",
                ["cnn", "lstm", "cnn_lstm"],
                format_func=lambda a: ARCH_DISPLAY_NAMES[a],
                key="hist_a",
            )
        with c_t2:
            t_ver = st.selectbox("Version", ["V1", "V2", "V3", "V4"], index=2, key="hist_v")
        with c_t3:
            t_seed = int(st.selectbox("Seed", [42, 123, 2026], index=2, key="hist_s"))

        run_row = neural_prod[
            (neural_prod["architecture"] == t_arch)
            & (neural_prod["version"] == t_ver)
            & (neural_prod["seed"] == t_seed)
        ]
        try:
            hist_df = load_production_run_history(t_arch, t_ver, t_seed)
            b_ep = (
                int(run_row["best_epoch"].iloc[0])
                if not run_row.empty
                else int(hist_df[hist_df["is_best_checkpoint"]]["epoch"].iloc[-1])
            )
            st.plotly_chart(
                plot_training_history_curves(
                    hist_df, f"{ARCH_DISPLAY_NAMES[t_arch]} {t_ver} Seed {t_seed}", best_epoch=b_ep
                ),
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(
                f"Individual history file unavailable ({exc}); production summary table remains accessible below."
            )

        render_formatted_table(
            neural_prod[
                [
                    "run_id",
                    "architecture",
                    "version",
                    "seed",
                    "epochs_completed",
                    "best_epoch",
                    "best_val_mixed_mae",
                    "best_val_clean_mae",
                    "early_stopped",
                    "runtime_sec",
                ]
            ],
            precision=3,
            height=340,
        )
        st.download_button(
            "Download Production Training Summary (CSV)",
            data=export_dataframe_csv_bytes(prod_train_df),
            file_name="trafficguard_d7_production_training_summary.csv",
            mime="text/csv",
        )
