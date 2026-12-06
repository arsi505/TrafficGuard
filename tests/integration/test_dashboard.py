"""D8 dashboard application, live inference, and frozen archive integration checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dashboard.navigation import PAGE_SPECS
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
from dashboard.services.model_service import list_available_production_models
from dashboard.services.robustness_service import simulate_window_for_dashboard
from streamlit.testing.v1 import AppTest


def _render_page(module_name: str) -> None:
    """Give each callable navigation page a source-backed AppTest entrypoint."""
    import importlib

    from dashboard.components.scenario_controls import ensure_session_defaults

    ensure_session_defaults()
    importlib.import_module(module_name).render()


def _render_missing_artifact() -> None:
    """Exercise the missing-artifact warning without touching evidence files."""
    from dashboard.components.status_panels import check_required_artifacts

    ok, missing = check_required_artifacts(["Intentionally Unknown D8 Artifact"])
    assert not ok
    assert missing == ["Intentionally Unknown D8 Artifact"]


@pytest.mark.parametrize("title,slug,module_name", PAGE_SPECS)
def test_page_renders(title: str, slug: str, module_name: str) -> None:
    """Exercise real page controls and chart construction with AppTest."""
    at = AppTest.from_function(_render_page, args=(module_name,), default_timeout=120).run()
    assert not at.exception, (title, [e.message for e in at.exception])
    assert not at.error, (title, [e.message for e in at.error])


def test_main_entrypoint_renders() -> None:
    """Check the deployed entrypoint and navigation boot."""
    app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]


def test_missing_artifact_blocks_operation() -> None:
    """Unknown or unavailable artifacts must never lead to placeholder results."""
    at = AppTest.from_function(_render_missing_artifact, default_timeout=120).run()
    assert not at.exception
    assert at.error


def test_production_index_and_frozen_prediction_equivalence() -> None:
    """Compare all architectures and versions on clean, primary, and held-out masks."""
    models = list_available_production_models()
    assert len(models) == 36
    window = get_window_sample_bundle("test", 1000)
    differences = []
    for pattern, missing_count in (("clean", 0), ("recent", 6), ("two_burst", 9)):
        sim = simulate_window_for_dashboard(window, pattern, missing_count)
        for architecture in ("cnn", "lstm", "cnn_lstm"):
            for version in ("V1", "V2", "V3", "V4"):
                live = run_live_single_inference(
                    sim["inputs_by_version"][version],
                    window["target_raw"],
                    architecture,
                    version,
                    42,
                )
                archived = lookup_archived_d7_prediction(live["run_id"], sim["scenario_id"], 1000)
                assert archived is not None
                assert live["actual_raw"] == archived["archived_actual_raw"]
                diff = abs(live["predicted_raw"] - archived["archived_pred_raw"])
                differences.append(diff)
                assert diff < 0.05, (architecture, version, sim["scenario_id"], diff)
    print(
        f"Frozen prediction differences: median={np.median(differences):.6f}, max={max(differences):.6f} v/h"
    )


def test_masked_hidden_traffic_does_not_affect_model_input() -> None:
    """Retrospective hidden observations must never enter inference tensors."""
    window = get_window_sample_bundle("test", 1000)
    original = simulate_window_for_dashboard(window, "recent", 12)
    altered = window.copy()
    altered["clean_traffic_raw"] = window["clean_traffic_raw"].copy()
    hidden = original["observation_mask"] == 0
    altered["clean_traffic_raw"][hidden] += 100_000
    rerun = simulate_window_for_dashboard(altered, "recent", 12)
    for version in ("V1", "V2", "V3", "V4"):
        np.testing.assert_array_equal(
            original["inputs_by_version"][version], rerun["inputs_by_version"][version]
        )


def test_forecasting_controls_and_exports() -> None:
    """Change model and scenario controls, then validate downloadable traces."""
    at = AppTest.from_function(
        _render_page, args=("dashboard.pages.03_forecasting_lab",), default_timeout=120
    ).run()
    arch = next(x for x in at.selectbox if x.label == "Neural Architecture")
    arch.set_value("lstm").run()
    version = next(x for x in at.selectbox if x.label == "Experimental Version")
    version.set_value("V4").run()
    pattern = next(x for x in at.selectbox if x.label == "Outage Pattern")
    pattern.set_value("two_burst").run()
    assert not at.exception
    assert not at.error

    window = get_window_sample_bundle("test", 1000)
    sim = simulate_window_for_dashboard(window, "two_burst", 9, "interactive", 123)
    prediction = run_live_single_inference(
        sim["inputs_by_version"]["V4"], window["target_raw"], "lstm", "V4", 42
    )
    payload = build_forecast_export_payload(window, sim, [prediction])
    json_data = export_json_bytes(payload)
    csv_data = export_dataframe_csv_bytes(build_simulation_diagnostics_df(sim, False))
    assert b"two_burst_k9" in json_data
    assert b"interactive" in json_data
    assert b"observation_mask" in csv_data


def test_comparison_degradation_aggregate_and_seed() -> None:
    """The degradation chart must render for both aggregate and individual runs."""
    at = AppTest.from_function(
        _render_page, args=("dashboard.pages.05_model_comparison",), default_timeout=120
    ).run()
    metric = next(x for x in at.selectbox if x.label == "Primary Metric")
    metric.set_value("Relative Degradation (%)").run()
    assert not at.exception
    mode = next(x for x in at.selectbox if x.label == "Aggregation / Seed View")
    mode.set_value("Seed 42").run()
    assert not at.exception
    assert not at.error
