"""Dark navy/charcoal scientific UI theme and Plotly layout styling."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.config import PALETTE


def apply_theme() -> None:
    """Inject clean, high-contrast desktop/projector CSS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg_primary"]};
            color: {PALETTE["text"]};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1440px;
        }}
        .tg-header-banner {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["teal"]};
            border-radius: 6px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.1rem;
        }}
        .tg-header-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin: 0;
        }}
        .tg-header-subtitle {{
            font-size: 0.92rem;
            color: {PALETTE["slate"]};
            margin-top: 0.25rem;
        }}
        .tg-kpi-card {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 6px;
            padding: 0.85rem 0.95rem;
            height: 100%;
            min-height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .tg-kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {PALETTE["slate"]};
            margin-bottom: 0.25rem;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .tg-kpi-value {{
            font-size: clamp(1.05rem, 1.35vw, 1.38rem);
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.25;
            white-space: nowrap;
        }}
        .tg-kpi-delta {{
            font-size: 0.8rem;
            color: {PALETTE["teal"]};
            margin-top: 0.25rem;
        }}
        .tg-badge-ok {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 4px;
            background-color: rgba(16, 185, 129, 0.16);
            border: 1px solid {PALETTE["green"]};
            color: #6EE7B7;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .tg-badge-warn {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 4px;
            background-color: rgba(245, 158, 11, 0.16);
            border: 1px solid {PALETTE["amber"]};
            color: #FCD34D;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .tg-section-title {{
            font-size: 1.12rem;
            font-weight: 600;
            color: {PALETTE["text"]};
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 0.35rem;
            margin-top: 1.0rem;
            margin-bottom: 0.75rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_layout(
    fig: go.Figure,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 420,
) -> go.Figure:
    """Apply consistent high-contrast Plotly dark navy scientific styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PALETTE["bg_surface"],
        plot_bgcolor=PALETTE["bg_primary"],
        font=dict(color=PALETTE["text"], size=12),
        title=dict(text=title, font=dict(size=14, color=PALETTE["text"])) if title else None,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        margin=dict(l=55, r=25, t=52 if title else 28, b=50),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.85)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(size=11),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor=PALETTE["border"])
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor=PALETTE["border"])
    return fig
