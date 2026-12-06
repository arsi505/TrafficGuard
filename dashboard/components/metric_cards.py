"""Consistent page headers, section titles, and responsive KPI metric cards."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st


def render_page_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    """Render standardized TrafficGuard dark-navy header banner."""
    badge_html = (
        f'<div style="margin-top:0.45rem;"><span class="tg-badge-ok">{html.escape(badge_text)}</span></div>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="tg-header-banner">
            <div class="tg-header-title">{html.escape(title)}</div>
            <div class="tg-header-subtitle">{html.escape(subtitle)}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render understated section divider heading."""
    st.markdown(f'<div class="tg-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_kpi_row(cards: list[dict[str, Any]], columns_per_row: int = 4) -> None:
    """Render balanced grid of scientific KPI summary cards."""
    for start in range(0, len(cards), columns_per_row):
        row_cards = cards[start : start + columns_per_row]
        cols = st.columns(len(row_cards))
        for col, card in zip(cols, row_cards, strict=True):
            label = html.escape(str(card.get("label", "")))
            value = html.escape(str(card.get("value", "")))
            delta = card.get("delta")
            delta_html = (
                f'<div class="tg-kpi-delta">{html.escape(str(delta))}</div>' if delta else ""
            )
            with col:
                st.markdown(
                    f"""
                    <div class="tg-kpi-card">
                        <div class="tg-kpi-label">{label}</div>
                        <div class="tg-kpi-value">{value}</div>
                        {delta_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        if start + columns_per_row < len(cards):
            st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
