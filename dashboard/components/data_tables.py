"""Formatted scientific data table helpers with explicit units and clean rounding."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_formatted_table(
    df: pd.DataFrame,
    precision: int = 2,
    height: int | None = None,
) -> None:
    """Display pandas DataFrame safely with consistent numeric precision."""
    if df.empty:
        st.warning("No rows match the active filter criteria.")
        return
    float_cols = df.select_dtypes(include=["float32", "float64"]).columns
    fmt_map = {col: f"{{:.{precision}f}}" for col in float_cols}
    styled = df.style.format(fmt_map, na_rep="—")
    st.dataframe(styled, width="stretch", hide_index=True, height=height or "content")
