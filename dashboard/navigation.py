"""Sidebar navigation, presentation demo selector, and page registry."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable

import streamlit as st

from dashboard.components.scenario_controls import ensure_session_defaults
from dashboard.config import APP_NAME, APP_SUBTITLE, PRESENTATION_SECTIONS, PROJECT_ROOT
from dashboard.services.artifact_service import inspect_system_artifacts

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_page_render(module_path: str) -> Callable[[], None]:
    """Import page module cleanly and return its render callable."""
    mod = importlib.import_module(module_path)
    return mod.render


PAGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Research Overview", "overview", "dashboard.pages.01_research_overview"),
    ("Dataset Explorer", "dataset", "dashboard.pages.02_dataset_explorer"),
    ("Forecasting Lab", "forecasting", "dashboard.pages.03_forecasting_lab"),
    ("Robustness Simulator", "simulator", "dashboard.pages.04_robustness_simulator"),
    ("Model Comparison", "comparison", "dashboard.pages.05_model_comparison"),
    ("Research Analytics", "analytics", "dashboard.pages.06_research_analytics"),
    ("Architecture Explorer", "architectures", "dashboard.pages.07_architecture_explorer"),
    ("System Information", "system", "dashboard.pages.08_system_information"),
)


def _apply_presentation_preset(mode_name: str) -> None:
    """Apply optional guided presentation defaults cleanly without touching D7 artifacts."""
    info = PRESENTATION_SECTIONS.get(mode_name)
    if not info:
        return
    if info["default_arch"]:
        st.session_state["selected_arch"] = info["default_arch"]
    if info["default_version"]:
        st.session_state["selected_version"] = info["default_version"]
    if info["default_pattern"]:
        st.session_state["selected_pattern"] = info["default_pattern"]
        if info["default_pattern"] in {"recent", "two_burst"}:
            st.session_state["selected_missing_count"] = (
                12 if info["default_pattern"] == "two_burst" else 6
            )


def build_navigation_pages() -> list[st.Page]:
    """Construct Streamlit Page registry for explicit st.navigation."""
    pages: list[st.Page] = []
    for title, url_path, mod_path in PAGE_SPECS:
        pages.append(st.Page(_load_page_render(mod_path), title=title, url_path=url_path))
    return pages


def render_sidebar_header_and_controls() -> None:
    """Render clean TrafficGuard sidebar branding, presentation selector, and artifact badge."""
    ensure_session_defaults()
    st.sidebar.markdown(f"### {APP_NAME}")
    st.sidebar.caption(APP_SUBTITLE)

    modes = list(PRESENTATION_SECTIONS.keys())
    curr_mode = st.session_state.get("presentation_mode", modes[0])
    chosen = st.sidebar.selectbox(
        "Presentation Demo Mode",
        options=modes,
        index=modes.index(curr_mode) if curr_mode in modes else 0,
        help="Convenient guided context presets for Arslan, Faraz, and Faria presentation sections.",
    )
    if chosen != curr_mode:
        st.session_state["presentation_mode"] = chosen
        _apply_presentation_preset(chosen)

    try:
        audit = inspect_system_artifacts()
        fp = audit["fingerprints"]
        n_ckpts = audit["counts"]["production_neural_checkpoints"]
        if len(audit["missing_required"]) == 0 and fp["d7_verification_passed"]:
            st.sidebar.success(
                f"Artifacts Verified ({fp['d7_checks_passed']}/{fp['d7_checks_total']}) • {n_ckpts}/36 Checkpoints"
            )
        elif len(audit["missing_required"]) == 0:
            st.sidebar.info(f"Core Artifacts Ready • {n_ckpts}/36 Checkpoints")
        else:
            st.sidebar.warning(f"{len(audit['missing_required'])} Required Artifact(s) Missing")
    except Exception:
        st.sidebar.warning("Artifact inspection unavailable")

    st.sidebar.divider()
    st.sidebar.caption("Local Scientific Research Application • UCI Metro Interstate (ID 492)")
