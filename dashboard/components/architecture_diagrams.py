"""Architecture layer flow specifications, parameter math, and diagram display helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from trafficguard.models.factory import build_model
from trafficguard.models.inspection import inspect_model
from trafficguard.utils.config import load_config, resolve_project_path


def get_architecture_specification_tables(
    architecture: str,
    version: str = "V4",
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Build exact layer-by-layer parameter breakdown directly from TrafficGuard model inspection."""
    cfg = load_config(config_path)
    model = build_model(architecture, version, config=cfg)
    info = inspect_model(model, batch_size=128)
    layer_rows = [
        {"Module / Layer": name, "Trainable Parameters": int(cnt)}
        for name, cnt in info["analytical_breakdown"].items()
    ]

    fig_map = {
        "cnn": resolve_project_path(
            "results/figures/architectures/01_cnn_architecture_diagram.png"
        ),
        "lstm": resolve_project_path(
            "results/figures/architectures/02_lstm_architecture_diagram.png"
        ),
        "cnn_lstm": resolve_project_path(
            "results/figures/architectures/03_cnn_lstm_architecture_diagram.png"
        ),
    }
    diag_path: Path | None = fig_map.get(architecture)
    return {
        "inspection": info,
        "layer_df": pd.DataFrame(layer_rows),
        "diagram_path": diag_path if diag_path and diag_path.is_file() else None,
    }


def render_optional_diagram_image(diagram_path: Path | None, caption: str) -> None:
    """Display D5 architecture PNG diagram when present or clean informational fallback."""
    if diagram_path is not None and diagram_path.is_file():
        st.image(str(diagram_path), caption=caption, use_container_width=True)
    else:
        st.info(
            "Pre-rendered architecture diagram image is optional and not currently present. "
            "Run `.\\.venv\\Scripts\\python.exe scripts\\verify_models.py` to generate it."
        )
