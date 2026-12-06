"""Page 5 — Model Comparison."""

from __future__ import annotations

import streamlit as st
from dashboard.components.charts import plot_model_comparison_bars, plot_scenario_heatmap
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import render_page_header, render_section_header
from dashboard.components.status_panels import check_required_artifacts, render_presentation_banner
from dashboard.config import ARCH_DISPLAY_NAMES, PALETTE
from dashboard.services.export_service import export_dataframe_csv_bytes
from dashboard.services.research_service import filter_comparison_results, load_d7_metric_table


def render() -> None:
    """Render Page 5 — Model Comparison."""
    render_page_header(
        title="Model Comparison — Full Phase D7 Experimental Explorer",
        subtitle="Compare CNN, LSTM, CNN-LSTM, Persistence, Seasonal Average, and Standard/Robust XGBoost across all 21 test scenarios",
        badge_text="924 Test Evaluations • 3-Seed Mean ± Sample SD (ddof=1)",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(["D7 Test Metrics Per Run CSV", "D7 Research Findings JSON"])
    if not ok:
        return

    per_run_df = load_d7_metric_table("test_metrics_per_run.csv")
    agg_df = load_d7_metric_table("test_metrics_aggregated.csv")
    degrad_df = load_d7_metric_table("robustness_degradation.csv")
    base_comp_df = load_d7_metric_table("baseline_comparison.csv")
    bench_df = load_d7_metric_table("trained_model_benchmark.csv")

    render_section_header("1. Interactive Experimental Filters")
    all_archs = sorted(agg_df["architecture"].unique().tolist())
    all_vers = sorted(agg_df["version"].unique().tolist())
    all_pats = sorted(agg_df["pattern"].unique().tolist())
    all_sevs = sorted(int(k) for k in agg_df["missing_count"].unique().tolist())

    f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
    with f1:
        sel_archs = st.multiselect(
            "Architectures & Baselines",
            options=all_archs,
            default=all_archs,
            format_func=lambda a: ARCH_DISPLAY_NAMES.get(a, a),
        )
    with f2:
        sel_vers = st.multiselect("Versions", options=all_vers, default=all_vers)
    with f3:
        agg_mode = st.selectbox(
            "Aggregation / Seed View",
            options=["Three-Seed Aggregate (Mean ± SD)", "Seed 42", "Seed 123", "Seed 2026"],
        )

    f4, f5 = st.columns(2)
    with f4:
        sel_pats = st.multiselect("Scenario Family / Pattern", options=all_pats, default=all_pats)
    with f5:
        sel_sevs = st.multiselect("Missing Hours (k)", options=all_sevs, default=all_sevs)

    f6, f7 = st.columns(2)
    with f6:
        cond_scope = st.selectbox(
            "Evaluation Condition Scope",
            options=[
                "All Scenarios (21)",
                "Clean Only (k=0)",
                "Primary Outages Only (16)",
                "Primary Conditions (17)",
                "Held-Out Two-Burst Only (4)",
            ],
        )
    with f7:
        metric_choice = st.selectbox(
            "Primary Metric",
            options=[
                "MAE (vehicles/h)",
                "RMSE (vehicles/h)",
                "Signed Mean Error (vehicles/h)",
                "Relative Degradation (%)",
            ],
        )

    is_seed_agg = agg_mode == "Three-Seed Aggregate (Mean ± SD)"
    if is_seed_agg:
        src_df = degrad_df if metric_choice == "Relative Degradation (%)" else agg_df
        filt = filter_comparison_results(
            src_df,
            architectures=sel_archs,
            versions=sel_vers,
            pattern_families=sel_pats,
            severities=sel_sevs,
            condition_scope=cond_scope,
        )
    else:
        seed_num = int(agg_mode.split()[-1])
        # Non-parametric baselines have seed=-1 in per_run_df; include them alongside chosen neural/XGB seed.
        seed_df = per_run_df[per_run_df["seed"].isin([seed_num, -1])]
        filt = filter_comparison_results(
            seed_df,
            architectures=sel_archs,
            versions=sel_vers,
            pattern_families=sel_pats,
            severities=sel_sevs,
            condition_scope=cond_scope,
        )

    if filt.empty:
        st.warning("No evaluation records match the selected filters.")
        return

    render_section_header("2. Comparative Accuracy & Robustness Visualizations")
    if is_seed_agg:
        run_rows = filter_comparison_results(
            per_run_df,
            architectures=sel_archs,
            versions=sel_vers,
            pattern_families=sel_pats,
            severities=sel_sevs,
            condition_scope=cond_scope,
        )
        metric_columns = {
            "MAE (vehicles/h)": ("mae", "mae_mean", "mae_std"),
            "RMSE (vehicles/h)": ("rmse", "rmse_mean", "rmse_std"),
            "Signed Mean Error (vehicles/h)": (
                "signed_mean_error",
                "signed_mean_error_mean",
                "signed_mean_error_std",
            ),
            "Relative Degradation (%)": (
                "relative_degradation_pct",
                "relative_degradation_pct_mean",
                "relative_degradation_pct_std",
            ),
        }
        source_col, y_col, s_col = metric_columns[metric_choice]
        if metric_choice == "Relative Degradation (%)":
            clean_mae = per_run_df[per_run_df["scenario_id"] == "clean"][
                ["architecture", "version", "seed", "mae"]
            ].rename(columns={"mae": "clean_mae"})
            run_rows = run_rows.merge(
                clean_mae, on=["architecture", "version", "seed"], validate="many_to_one"
            )
            run_rows[source_col] = (
                100.0 * (run_rows["mae"] - run_rows["clean_mae"]) / run_rows["clean_mae"]
            )
        per_seed = run_rows.groupby(["architecture", "version", "seed"], as_index=False)[
            source_col
        ].mean()
        bar_df = per_seed.groupby(["architecture", "version"], as_index=False).agg(
            **{y_col: (source_col, "mean"), s_col: (source_col, "std")}
        )
        bar_df = bar_df.sort_values(y_col)
        st.plotly_chart(plot_model_comparison_bars(bar_df, y_col, s_col), use_container_width=True)
        st.caption(
            "Bars average the selected scenarios within each run, then across seeds. Error bars show sample SD (ddof=1) of those run averages; deterministic baselines have n=1."
        )
    else:
        m_map = {
            "MAE (vehicles/h)": "mae",
            "RMSE (vehicles/h)": "rmse",
            "Signed Mean Error (vehicles/h)": "signed_mean_error",
            "Relative Degradation (%)": "relative_degradation_pct",
        }
        col = m_map[metric_choice]
        if metric_choice == "Relative Degradation (%)":
            clean_mae = per_run_df[per_run_df["scenario_id"] == "clean"][
                ["architecture", "version", "seed", "mae"]
            ].rename(columns={"mae": "clean_mae"})
            filt = filt.merge(
                clean_mae, on=["architecture", "version", "seed"], validate="many_to_one"
            )
            filt[col] = 100.0 * (filt["mae"] - filt["clean_mae"]) / filt["clean_mae"]
        bar_df = (
            filt.groupby(["architecture", "version"], as_index=False)
            .agg(**{col: (col, "mean")})
            .sort_values(col)
        )
        st.plotly_chart(plot_model_comparison_bars(bar_df, col, None), use_container_width=True)

    hm_metric = (
        "relative_degradation_pct_mean"
        if is_seed_agg and metric_choice == "Relative Degradation (%)"
        else ("mae_mean" if is_seed_agg else col)
    )
    st.plotly_chart(plot_scenario_heatmap(filt, metric_col=hm_metric), use_container_width=True)

    render_section_header("3. Macro Summary, Training Cost & Benchmarked Inference Latency")
    sub_base = base_comp_df[
        base_comp_df["architecture"].isin(sel_archs) & base_comp_df["version"].isin(sel_vers)
    ].copy()
    sub_base["architecture"] = sub_base["architecture"].map(lambda a: ARCH_DISPLAY_NAMES.get(a, a))
    show_cols = [
        "architecture",
        "version",
        "n_seeds",
        "clean_mae_mean",
        "clean_mae_std",
        "primary_outage_mae_mean_mean",
        "primary_outage_mae_mean_std",
        "held_out_mae_mean_mean",
        "held_out_mae_mean_std",
        "all_21_mae_mean_mean",
        "worst_mae_mean",
        "parameter_count",
        "mean_train_runtime_sec",
    ]
    render_formatted_table(sub_base[show_cols], precision=2)

    with st.expander(
        "Computational Efficiency Benchmark Provenance (`trained_model_benchmark.csv`)",
        expanded=False,
    ):
        st.markdown(
            f'<span style="color:{PALETTE["teal"]};font-size:0.86rem;">'
            "Benchmark Note: Neural latency and VRAM measurements were recorded on **finalized V4 seed-42 checkpoints** "
            "(CPU and CUDA GTX 1650) alongside production baseline instances. Pure model forward pass is separated explicitly "
            "from D4 feature-preparation time (`~0.484 ms` for batch 128). V4 latency measurements are NOT attributed directly to V3."
            "</span>",
            unsafe_allow_html=True,
        )
        render_formatted_table(bench_df, precision=4)

    render_section_header("4. Filtered Evaluation Records & CSV Export")
    render_formatted_table(filt, precision=3, height=340)
    st.download_button(
        "Export Filtered Comparison Results (CSV)",
        data=export_dataframe_csv_bytes(filt),
        file_name="trafficguard_d7_filtered_comparison.csv",
        mime="text/csv",
    )
