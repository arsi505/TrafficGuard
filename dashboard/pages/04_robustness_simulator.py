"""Page 4 — Robustness Simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from dashboard.components.charts import plot_robustness_simulation_timeline
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import (
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.components.scenario_controls import (
    render_model_selector,
    render_scenario_selector,
    render_window_selector,
)
from dashboard.components.status_panels import check_required_artifacts, render_presentation_banner
from dashboard.config import ARCH_DISPLAY_NAMES, PALETTE, VERSION_DESCRIPTIONS
from dashboard.services.dataset_service import get_window_sample_bundle
from dashboard.services.export_service import (
    build_forecast_export_payload,
    build_simulation_diagnostics_df,
    export_dataframe_csv_bytes,
    export_json_bytes,
)
from dashboard.services.inference_service import (
    lookup_archived_d7_prediction,
    run_live_single_inference,
)
from dashboard.services.robustness_service import simulate_window_for_dashboard

from trafficguard.robustness.reliability_features import get_version_spec


def render() -> None:
    """Render Page 4 — Robustness Simulator."""
    render_page_header(
        title="Robustness Simulator — Controlled Sensor Outage Stress Testing",
        subtitle="Inspect corruption, causal forward-fill, seasonal fallback, observation masks, staleness features, and live model predictions",
        badge_text="Authoritative D4 Pipeline • Causal Zero-Leakage Enforced",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(
        [
            "Prepared Train/Val/Test NPZ",
            "Frozen Scaler",
            "Historical Fallback Profiles",
            "D4 Scenario Manifest",
        ]
    )
    if not ok:
        return

    render_section_header("1. Select Historical Window, Outage Scenario & Model")
    partition, window_idx = render_window_selector(key_prefix="sim")
    scen_ctrl = render_scenario_selector(key_prefix="sim")
    arch, ver, seed, dev = render_model_selector(key_prefix="sim")

    c_opt1, c_opt2 = st.columns(2)
    with c_opt1:
        reveal_hidden = st.checkbox(
            "Reveal hidden original traffic measurements (retrospective diagnostic only — NEVER fed to models)",
            value=False,
        )
    with c_opt2:
        compare_versions = st.checkbox(
            "Compare all V1–V4 versions of the selected architecture on this exact mask",
            value=True,
        )

    window_bundle = get_window_sample_bundle(partition=partition, window_idx=window_idx)
    sim_bundle = simulate_window_for_dashboard(
        window_bundle=window_bundle,
        pattern=scen_ctrl["pattern"],
        missing_count=scen_ctrl["missing_count"],
        simulation_mode=scen_ctrl["simulation_mode"],
        custom_seed=scen_ctrl["custom_seed"],
    )

    if sim_bundle["pattern"] == "recent":
        st.warning(
            f"**Recent Temporal Outage Active (`{sim_bundle['scenario_id']}`):** The latest **{sim_bundle['missing_count']}** "
            "measurements immediately preceding the target timestamp `t` are unavailable; the model receives causally forward-filled values."
        )
    elif sim_bundle["is_held_out"]:
        st.info(
            f"**Held-Out Unseen Pattern Active (`{sim_bundle['scenario_id']}`):** Two disjoint outage bursts; "
            "this pattern was strictly excluded from training augmentation and shared validation."
        )

    versions_to_run = ("V1", "V2", "V3", "V4") if compare_versions else (ver,)
    ver_rows = []
    try:
        for v_item in versions_to_run:
            ver_rows.append(
                run_live_single_inference(
                    model_input_2d=sim_bundle["inputs_by_version"][v_item],
                    target_raw=sim_bundle["target_raw"],
                    architecture=arch,
                    version=v_item,
                    seed=seed,
                    device_str=dev,
                )
            )
    except Exception as exc:
        st.error(f"Live simulation inference failed: {exc}")
        return

    selected_pred = next(r for r in ver_rows if r["version"] == ver)
    obs_mask = sim_bundle["observation_mask"]
    n_avail = int(obs_mask.sum())
    max_stale = int(sim_bundle["raw_staleness"].max())

    render_kpi_row(
        [
            {
                "label": "Scenario ID",
                "value": sim_bundle["scenario_id"],
                "delta": f"Seed {sim_bundle['seed_used']} ({'Frozen D7' if sim_bundle['simulation_mode'] == 'reproduce_d7' else 'Interactive'})",
            },
            {
                "label": "Available / Missing Hours",
                "value": f"{n_avail} / {24 - n_avail}",
                "delta": f"Max staleness: {max_stale}h (norm: {max_stale / 24.0:.3f})",
            },
            {
                "label": f"{ARCH_DISPLAY_NAMES.get(arch, arch)} {ver} Forecast",
                "value": f"{selected_pred['predicted_raw']:.1f} v/h",
                "delta": f"Actual target: {sim_bundle['target_raw']:.1f} v/h",
            },
            {
                "label": "Forecast Error",
                "value": f"{selected_pred['abs_error']:.2f} v/h",
                "delta": f"Signed: {selected_pred['signed_error']:+.2f} v/h",
            },
        ]
    )

    st.plotly_chart(
        plot_robustness_simulation_timeline(
            sim_bundle=sim_bundle,
            predictions=[selected_pred],
            reveal_hidden=reveal_hidden,
        ),
        use_container_width=True,
    )

    if reveal_hidden:
        st.markdown(
            f'<span style="color:{PALETTE["amber"]};font-size:0.86rem;">'
            "Hollow gray circles show the original recorded measurements hidden during simulation. "
            "They are displayed strictly as retrospective diagnostics and never enter model input tensors."
            "</span>",
            unsafe_allow_html=True,
        )

    if len(ver_rows) > 1:
        render_section_header(
            f"2. Live Cross-Version Comparison ({ARCH_DISPLAY_NAMES.get(arch, arch)}, Seed {seed})"
        )
        ver_df = pd.DataFrame(ver_rows)[
            [
                "version",
                "predicted_raw",
                "actual_raw",
                "abs_error",
                "signed_error",
                "parameter_count",
                "latency_ms",
            ]
        ]
        render_formatted_table(ver_df, precision=3)

    if partition == "test" and sim_bundle["simulation_mode"] == "reproduce_d7":
        archived = lookup_archived_d7_prediction(
            run_id=selected_pred["run_id"],
            scenario_id=sim_bundle["scenario_id"],
            test_window_idx=window_idx,
        )
        if archived is not None:
            diff = abs(selected_pred["predicted_raw"] - archived["archived_pred_raw"])
            st.caption(
                f"Archived D7 match (`{archived['run_id']}` / `{archived['scenario_id']}`): "
                f"archived=`{archived['archived_pred_raw']:.2f} v/h` vs live=`{selected_pred['predicted_raw']:.2f} v/h` "
                f"(`|Δ| = {diff:.4f} v/h`)."
            )

    render_section_header("3. Reliability Feature & Imputation Technical Explanation")
    spec = get_version_spec(ver)
    st.markdown(
        f"""
        - **Selected Input Schema (`{ver}`):** Tensor shape `(24, {spec.num_features})` — {VERSION_DESCRIPTIONS[ver]}.
        - **Why Inputs Are Corrupted:** Controlled binary outage masks (`1 = observed`, `0 = missing`) hide specific historical traffic steps (`traffic_volume` is set to `NaN` prior to imputation so hidden values cannot leak).
        - **Causal Forward-Fill & Leading Fallback:** Missing observations carry forward only the most recent observed measurement (`t' < t`) within the 24-hour window. If leading hours (`t=0..k`) are missing before any observed measurement, causal imputation falls back to the **training-only** hierarchical seasonal average (`weekday & hour -> hour -> global training mean` from `historical_profiles.json`).
        - **Observation Mask (`V3`, `V4`):** Explicitly flags whether each hourly slot is a genuine measurement (`1.0`) or causally imputed (`0.0`).
        - **Staleness Feature (`V4`):** Counts consecutive elapsed missing hours (`0` when observed, incrementing `+1` across outages starting at `1` for leading missing hours, resetting to `0` immediately upon a fresh observation, and normalized by `24`).
        - **Important Empirical Nuance:** Although `V1` was trained only on clean inputs, it can still receive causally imputed corrupted inputs at evaluation time. Moreover, **`V4` is not universally superior to `V3`**: D7 experiments proved `V4` improved `LSTM`, whereas `1D-CNN` and `CNN-LSTM` performed better on mask-only `V3`.
        """
    )

    with st.expander("Inspect Tabular Model Input Features (Raw vs. Normalized)", expanded=False):
        diag_df = build_simulation_diagnostics_df(sim_bundle, reveal_hidden=reveal_hidden)
        diag_df["model_traffic_normalized"] = sim_bundle["inputs_by_version"][ver][:, 0]
        render_formatted_table(diag_df, precision=3, height=340)

    render_section_header("4. Export Simulation Diagnostics")
    c_dl1, c_dl2 = st.columns(2)
    diag_export = build_simulation_diagnostics_df(sim_bundle, reveal_hidden=reveal_hidden)
    diag_export["architecture"] = arch
    diag_export["version"] = ver
    diag_export["seed"] = seed
    diag_export["scenario_id"] = sim_bundle["scenario_id"]
    diag_export["simulation_mode"] = sim_bundle["simulation_mode"]
    with c_dl1:
        st.download_button(
            "Download Imputation & Staleness Table (CSV)",
            data=export_dataframe_csv_bytes(diag_export),
            file_name=f"robustness_sim_{partition}_{window_idx}_{sim_bundle['scenario_id']}_{arch}_{ver}.csv",
            mime="text/csv",
        )
    with c_dl2:
        payload = build_forecast_export_payload(window_bundle, sim_bundle, ver_rows)
        st.download_button(
            "Download Full Simulation Report (JSON)",
            data=export_json_bytes(payload),
            file_name=f"robustness_sim_{partition}_{window_idx}_{sim_bundle['scenario_id']}_{arch}_{ver}.json",
            mime="application/json",
        )
