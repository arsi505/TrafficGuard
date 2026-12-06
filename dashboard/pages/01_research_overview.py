"""Page 1 — Research Overview."""

from __future__ import annotations

import streamlit as st
from dashboard.components.charts import plot_ablation_deltas, plot_model_comparison_bars
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import (
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.components.status_panels import check_required_artifacts, render_presentation_banner
from dashboard.config import ACADEMIC_TITLE, APP_NAME, ARCH_DISPLAY_NAMES
from dashboard.services.artifact_service import inspect_system_artifacts
from dashboard.services.dataset_service import load_dataset_metadata
from dashboard.services.research_service import load_d7_metric_table, load_research_findings


def render() -> None:
    """Render Page 1 — Research Overview."""
    render_page_header(
        title=f"{APP_NAME} — Research Overview",
        subtitle=ACADEMIC_TITLE,
        badge_text="Phase D7 Complete • 924 Evaluations Verified",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(
        [
            "D2 Data Audit Report",
            "D3 Preprocessing Manifest",
            "D7 Protocol Lock",
            "Validation Model Selection",
            "D7 Test Metrics Per Run CSV",
            "D7 Ablation Results CSV",
            "D7 Research Findings JSON",
            "D7 Verification Report",
        ]
    )
    if not ok:
        return

    audit = inspect_system_artifacts()
    ds_meta = load_dataset_metadata()
    res = load_research_findings()
    baseline_df = load_d7_metric_table("baseline_comparison.csv")
    ablation_df = load_d7_metric_table("ablation_results.csv")

    raw_rows = int(ds_meta["data_audit"]["dimensions"]["raw_row_count"])
    unique_hours = int(
        ds_meta["preprocessing_summary"]["cleaning_summary"]["final_unique_timestamps"]
    )
    total_windows = int(ds_meta["split_manifest"]["total_window_count"])
    lock_counts = res["protocol_lock"]["expected_counts"]
    best_test = res["findings"]["best_overall_test_family"]
    val_sel = res["validation_selection"]["selected_family"]
    fp = audit["fingerprints"]
    ranked = baseline_df.sort_values("all_21_mae_mean_mean").reset_index(drop=True)
    runners_up = ranked.iloc[1:4]
    runners_up_text = ", ".join(
        f"{ARCH_DISPLAY_NAMES.get(row.architecture, row.architecture)} {row.version} ({row.all_21_mae_mean_mean:.2f})"
        for row in runners_up.itertuples()
    )

    render_kpi_row(
        [
            {
                "label": "Original Dataset Records",
                "value": f"{raw_rows:,}",
                "delta": "UCI ID 492 (CC BY 4.0)",
            },
            {
                "label": "Unique Hourly Observations",
                "value": f"{unique_hours:,}",
                "delta": "2,589 continuous segments",
            },
            {
                "label": "Model-Ready Windows",
                "value": f"{total_windows:,}",
                "delta": "13,620 / 7,541 / 7,662",
            },
            {
                "label": "Completed Neural Runs",
                "value": f"{audit['counts']['production_neural_checkpoints']} / {lock_counts['neural_runs']}",
                "delta": "3 arch × 4 ver × 3 seeds",
            },
            {
                "label": "Evaluation Scenarios",
                "value": f"{lock_counts['total_scenarios']}",
                "delta": "17 primary + 4 held-out",
            },
            {
                "label": "Completed Evaluations",
                "value": f"{lock_counts['total_evaluations']:,}",
                "delta": f"{lock_counts['logical_predictions_total']:,} test predictions",
            },
            {
                "label": "Best Overall Test MAE",
                "value": f"{best_test['all_21_mae_mean']:.2f} v/h",
                "delta": f"{ARCH_DISPLAY_NAMES.get(best_test['architecture'], best_test['architecture'])} {best_test['version']}",
            },
            {
                "label": "Scientific Integrity",
                "value": f"{fp['d7_checks_passed']} / {fp['d7_checks_total']} Passed",
                "delta": "Raw & D3/D6/D7 verified"
                if fp["d7_verification_passed"]
                else "Attention needed",
            },
        ],
        columns_per_row=4,
    )

    render_section_header("Research Motivation & Experimental Matrix")
    c_left, c_right = st.columns([1.25, 1.0])
    with c_left:
        st.markdown(
            """
            Traffic loop detectors frequently suffer transient telemetry dropouts and sustained outages.
            Standard deep learning models (`V1`) trained solely on clean 24-hour histories degrade sharply
            when observations immediately preceding prediction (`recent` outages) go missing.

            **TrafficGuard** systematically investigates:
            - **Three Neural Architectures:** `1D-CNN` *(Faria's section)*, `LSTM` *(Faraz's section)*, and `CNN-LSTM` *(Arslan's section)* plus four conventional baselines (`Persistence`, `Seasonal Average`, `XGBoost-Standard`, `XGBoost-Robust`).
            - **Four Controlled Reliability Versions:**
              - **V1:** Clean-only training (`24 × 7` standard features)
              - **V2:** Mixed-outage training (`24 × 7`, causal forward-fill + training seasonal fallback)
              - **V3:** Mixed-outage training + explicit binary **observation mask** (`24 × 8`)
              - **V4:** Mixed-outage training + observation mask + normalized **staleness** (`24 × 9`)
            """
        )
    with c_right:
        st.info(
            f"**Pre-Test Validation Selection vs. Test Outcome:**  \n"
            f"Before any test evaluation (`validation_model_selection.json`), **`{ARCH_DISPLAY_NAMES.get(val_sel['architecture'], val_sel['architecture'])} {val_sel['version']}`** "
            f"achieved the best shared validation score (`{val_sel['val_mixed_mae_mean']:.2f} ± {val_sel['val_mixed_mae_std']:.2f}` vehicles/hour).  \n\n"
            f"On the frozen `7,662`-sample test set across all `21` conditions, **`{ARCH_DISPLAY_NAMES.get(best_test['architecture'], best_test['architecture'])} {best_test['version']}`** "
            f"also ranked **#1 overall (`{best_test['all_21_mae_mean']:.2f} ± {best_test['all_21_mae_std']:.2f}` MAE)**. "
            f"The next three test-ranked configurations were {runners_up_text} vehicles/hour MAE."
        )

    render_section_header("Overall Architecture & Baseline Comparison (All 21 Test Scenarios)")
    fig_comp = plot_model_comparison_bars(
        baseline_df.sort_values("all_21_mae_mean_mean"),
        metric_col="all_21_mae_mean_mean",
        std_col="all_21_mae_mean_std",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    render_section_header("V1 → V4 Incremental Ablation Summary (Primary Outages Mean)")
    st.plotly_chart(plot_ablation_deltas(ablation_df, "primary_outages"), use_container_width=True)
    prim_abl = ablation_df[ablation_df["slice"] == "primary_outages"][
        [
            "architecture",
            "transition",
            "delta_mae_mean",
            "relative_change_pct_mean",
            "seed_wins_for_to_version",
        ]
    ].copy()
    prim_abl["architecture"] = prim_abl["architecture"].map(lambda a: ARCH_DISPLAY_NAMES.get(a, a))
    render_formatted_table(prim_abl, precision=2, height=360)

    render_section_header("Application Quick-Start Guidance")
    st.markdown(
        """
        - **Dataset Explorer:** Inspect original gaps, chronological split boundaries, and diurnal traffic profiles.
        - **Forecasting Lab:** Load real production checkpoints (`best_model.pt`) for live PyTorch inference and cross-model comparison.
        - **Robustness Simulator:** Apply `early`, `middle`, `recent`, `random`, or unseen `two_burst` outages (`0–12h`) and inspect causal imputation, masks, and staleness side by side.
        - **Model Comparison & Research Analytics:** Filter all `924` D7 evaluations, paired ablations, severity curves, error diagnostics, and training histories.
        """
    )
