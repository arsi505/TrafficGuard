"""Main Streamlit entrypoint for TrafficGuard Interactive Deep Learning Research Application."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from dashboard.config import APP_NAME  # noqa: E402
from dashboard.navigation import (  # noqa: E402
    build_navigation_pages,
    render_sidebar_header_and_controls,
)
from dashboard.theme import apply_theme  # noqa: E402


def main() -> None:
    """Configure page layout, apply dark navy scientific theme, and dispatch page navigation."""
    st.set_page_config(
        page_title=f"{APP_NAME} — Research Application",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()
    render_sidebar_header_and_controls()
    pages = build_navigation_pages()
    active_page = st.navigation(pages)
    active_page.run()


if __name__ == "__main__":
    main()
