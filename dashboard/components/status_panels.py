"""Status banners, missing-artifact guards, and guided presentation mode callouts."""

from __future__ import annotations

import streamlit as st

from dashboard.config import PRESENTATION_SECTIONS
from dashboard.services.artifact_service import inspect_system_artifacts


def check_required_artifacts(required_names: list[str]) -> tuple[bool, list[str]]:
    """Verify specific required artifact names exist, displaying actionable CLI instructions if not."""
    audit = inspect_system_artifacts()
    by_name = {s.name: s for s in audit["statuses"]}
    missing = [name for name in required_names if name not in by_name or not by_name[name].exists]
    if not missing:
        return True, []

    st.error(
        "Required project artifact(s) missing for this operation. "
        "TrafficGuard will not synthesize placeholder predictions or metrics."
    )
    for name in missing:
        if name not in by_name:
            st.markdown(
                f"- **{name}** — artifact specification is unavailable; inspect System Information."
            )
        else:
            stat = by_name[name]
            st.markdown(
                f"- **{stat.name}** (`{stat.path}`) — needed for *{stat.required_for}*  \n"
                f"  Reproduction command: `{stat.repro_command}`"
            )
    return False, missing


def render_presentation_banner() -> None:
    """Display contextual presentation cue when a team presentation workflow is active."""
    mode = st.session_state.get("presentation_mode", "Standard Research Mode")
    info = PRESENTATION_SECTIONS.get(mode)
    if not info or info["speaker"] is None:
        return
    st.info(
        f"**Presentation Mode — {info['speaker']}:** {info['summary']}  \n"
        f"*Recommended page:* **{info['recommended_page']}**"
    )
