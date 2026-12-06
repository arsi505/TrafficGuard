"""Page 3 — Forecasting Lab."""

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
from dashboard.config import ARCH_DISPLAY_NAMES
from dashboard.services.dataset_service import get_window_sample_bundle
from dashboard.services.export_service import (
    build_forecast_export_payload,
    export_dataframe_csv_bytes,
    export_json_bytes,
)
from dashboard.services.inference_service import (
    lookup_archived_d7_prediction,
    run_live_single_inference,
    run_multi_architecture_live_comparison,
)
from dashboard.services.model_service import get_validation_selected_default
from dashboard.services.robustness_service import simulate_window_for_dashboard


def render() -> None:
    """Render Page 3 — Forecasting Lab."""
    render_page_header(
        title="Forecasting Lab — Live Model Inference",
        subtitle="Real PyTorch checkpoint loading, forward propagation, inverse Z-score scaling, and cross-architecture comparison",
        badge_text="Live Checkpoint Inference • Zero Precomputed Substitution",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(
        [
            "Prepared Train/Val/Test NPZ",
            "Frozen Scaler",
            "Historical Fallback Profiles",
            "Validation Model Selection",
        ]
    )
    if not ok:
        return

    val_def = get_validation_selected_default()
    st.caption(
        f"Default model initialized from pre-test validation selection (`validation_model_selection.json`): "
        f"**{ARCH_DISPLAY_NAMES.get(val_def['architecture'], val_def['architecture'])} {val_def['version']} (seed {val_def['seed']})**."
    )

    render_section_header("1. Model, Window & Input Condition Controls")
    arch, ver, seed, dev = render_model_selector(key_prefix="lab")
    partition, window_idx = render_window_selector(key_prefix="lab")
    scen_ctrl = render_scenario_selector(key_prefix="lab")

    window_bundle = get_window_sample_bundle(partition=partition, window_idx=window_idx)
    sim_bundle = simulate_window_for_dashboard(
        window_bundle=window_bundle,
        pattern=scen_ctrl["pattern"],
        missing_count=scen_ctrl["missing_count"],
        simulation_mode=scen_ctrl["simulation_mode"],
        custom_seed=scen_ctrl["custom_seed"],
    )

    compare_all = st.checkbox(
        "Compare all three neural architectures live (1D-CNN, LSTM, CNN-LSTM) on this identical window & condition",
        value=True,
    )

    try:
        primary_res = run_live_single_inference(
            model_input_2d=sim_bundle["inputs_by_version"][ver],
            target_raw=sim_bundle["target_raw"],
            architecture=arch,
            version=ver,
            seed=seed,
            device_str=dev,
        )
        all_preds = [primary_res]
        comp_df: pd.DataFrame | None = None
        if compare_all:
            comp_df = run_multi_architecture_live_comparison(
                inputs_by_version=sim_bundle["inputs_by_version"],
                target_raw=sim_bundle["target_raw"],
                version=ver,
                seed=seed,
                device_str=dev,
            )
            all_preds = comp_df.to_dict(orient="records")
    except Exception as exc:
        st.error(
            f"Live checkpoint inference failed for `{arch} {ver} seed={seed}`: {exc}. "
            "Ensure production checkpoints exist under `checkpoints/production/`."
        )
        return

    render_section_header("2. Live Inference Result & Checkpoint Provenance")
    render_kpi_row(
        [
            {
                "label": "Actual Target Volume",
                "value": f"{primary_res['actual_raw']:.1f} v/h",
                "delta": str(sim_bundle["target_timestamp"]),
            },
            {
                "label": "Live Predicted Volume",
                "value": f"{primary_res['predicted_raw']:.1f} v/h",
                "delta": f"{ARCH_DISPLAY_NAMES.get(arch, arch)} {ver} (seed {seed})",
            },
            {
                "label": "Absolute Error",
                "value": f"{primary_res['abs_error']:.2f} v/h",
                "delta": f"Signed: {primary_res['signed_error']:+.2f} v/h",
            },
            {
                "label": "Measured Live Latency",
                "value": f"{primary_res['latency_ms']:.3f} ms",
                "delta": f"Device: {primary_res['device_used']} • {primary_res['parameter_count']:,} params",
            },
        ]
    )

    st.plotly_chart(
        plot_robustness_simulation_timeline(sim_bundle, predictions=all_preds, reveal_hidden=False),
        use_container_width=True,
    )

    if comp_df is not None:
        render_section_header("Live Multi-Architecture Comparison Table")
        disp_comp = comp_df[
            [
                "architecture",
                "version",
                "seed",
                "predicted_raw",
                "actual_raw",
                "abs_error",
                "signed_error",
                "parameter_count",
                "latency_ms",
                "device_used",
            ]
        ].copy()
        disp_comp["architecture"] = disp_comp["architecture"].map(
            lambda a: ARCH_DISPLAY_NAMES.get(a, a)
        )
        render_formatted_table(disp_comp, precision=3)

    with st.expander("Selected Production Checkpoint Metadata", expanded=False):
        st.json(
            {
                "run_id": primary_res["run_id"],
                "best_epoch_selected_on_validation": primary_res["best_epoch"],
                "best_val_mixed_mae_vph": round(primary_res["best_val_mixed_mae"], 4),
                "parameter_count": primary_res["parameter_count"],
                "device_used": primary_res["device_used"],
                "predicted_normalized": round(primary_res["predicted_normalized"], 6),
                "scenario_id": sim_bundle["scenario_id"],
                "mask_sha256": sim_bundle["mask_sha256"],
            }
        )

    # Clearly separated optional archived D7 prediction check (test + reproduce_d7 only).
    if partition == "test" and scen_ctrl["simulation_mode"] == "reproduce_d7":
        archived = lookup_archived_d7_prediction(
            run_id=primary_res["run_id"],
            scenario_id=sim_bundle["scenario_id"],
            test_window_idx=window_idx,
        )
        with st.expander(
            "Archived D7 Reference Check (Frozen Test Prediction Archive)", expanded=False
        ):
            if archived is None:
                st.info("Archived prediction `.npz` files are optional and not available on disk.")
            else:
                diff = abs(primary_res["predicted_raw"] - archived["archived_pred_raw"])
                st.markdown(
                    f"Archived D7 result for `{archived['run_id']}` under `{archived['scenario_id']}`: "
                    f"**{archived['archived_pred_raw']:.2f} v/h** (live forward pass: **{primary_res['predicted_raw']:.2f} v/h**, "
                    f"`|live - archived| = {diff:.4f} v/h`)."
                )

    render_section_header("3. Export Live Forecast")
    e1, e2 = st.columns(2)
    export_df = pd.DataFrame(all_preds).drop(columns=["checkpoint_path"], errors="ignore")
    export_df["checkpoint_identity"] = export_df["run_id"]
    export_df["partition"] = partition
    export_df["window_idx"] = window_idx
    export_df["sample_id"] = window_bundle["sample_id"]
    export_df["target_timestamp"] = str(window_bundle["target_timestamp"])
    export_df["scenario_id"] = sim_bundle["scenario_id"]
    export_df["simulation_mode"] = sim_bundle["simulation_mode"]

    with e1:
        st.download_button(
            "Download Forecast Comparison (CSV)",
            data=export_dataframe_csv_bytes(export_df),
            file_name=f"forecast_lab_{partition}_{window_idx}_{sim_bundle['scenario_id']}.csv",
            mime="text/csv",
        )
    with e2:
        payload = build_forecast_export_payload(window_bundle, sim_bundle, all_preds)
        st.download_button(
            "Download Full Forecast & Window Trace (JSON)",
            data=export_json_bytes(payload),
            file_name=f"forecast_lab_{partition}_{window_idx}_{sim_bundle['scenario_id']}.json",
            mime="application/json",
        )
