"""Page 7 — Architecture Explorer."""

from __future__ import annotations

import streamlit as st
from dashboard.components.architecture_diagrams import (
    get_architecture_specification_tables,
    render_optional_diagram_image,
)
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import render_page_header, render_section_header
from dashboard.components.status_panels import render_presentation_banner
from dashboard.services.research_service import load_d7_metric_table


def render() -> None:
    """Render Page 7 — Architecture Explorer."""
    render_page_header(
        title="Architecture Explorer — Neural Network Design & Parameter Verification",
        subtitle="Unified TrafficForecastModel specifications across 1D-CNN, LSTM, and CNN-LSTM (verified in Phase D5)",
        badge_text="Presentation Sections: Faria (CNN) • Faraz (LSTM) • Arslan (CNN-LSTM)",
    )
    render_presentation_banner()

    st.caption(
        "Attribution Note: Tab titles designate each team member's academic presentation section (`CNN` — Faria, `LSTM` — Faraz, `CNN-LSTM` — Arslan); "
        "all models are implemented within the unified `src/trafficguard/models/` package."
    )

    ver_inspect = st.selectbox(
        "Inspect Parameter Breakdown for Experimental Version",
        options=["V1", "V2", "V3", "V4"],
        index=3,
    )

    tab_cnn, tab_lstm, tab_cl = st.tabs(
        [
            "1D-CNN (Faria)",
            "LSTM (Faraz)",
            "CNN-LSTM (Arslan)",
        ]
    )

    with tab_cnn:
        spec = get_architecture_specification_tables("cnn", version=ver_inspect)
        info = spec["inspection"]
        render_section_header(
            f"TrafficCNN ({ver_inspect}, Input Shape (B, 24, {info['input_size']}))"
        )
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.markdown(
                """
                **Layer-by-Layer Forward Pipeline:**
                1. **Input:** `(B, 24, F)` historical window (`F=7` V1/V2, `F=8` V3, `F=9` V4).
                2. **Channel-First Transpose:** `(B, 24, F) -> (B, F, 24)`.
                3. **Conv Block 1:** `Conv1d(F, 32, kernel_size=3, stride=1, padding=1)` + `ReLU` → `(B, 32, 24)`.
                4. **Conv Block 2:** `Conv1d(32, 64, kernel_size=3, stride=1, padding=1)` + `ReLU` → `(B, 64, 24)`.
                5. **Flattening:** `Flatten(start_dim=1)` → `(B, 1536)` combining features across all 24 historical steps.
                6. **Dense Hidden:** `Linear(1536, 32)` + `ReLU` → `(B, 32)`.
                7. **Regression Output:** `Linear(32, 1)` → `(B, 1)` normalized forecast.

                **Receptive Field & Causality:** Two stacked `k=3, p=1` layers yield a 5-hour receptive field within the closed `[t-24 .. t-1]` historical window (symmetric inside historical input; zero access to `>= t`).
                """
            )
            st.latex(
                r"y_{c_{\text{out}}, t} = \text{ReLU}\!\left(b_{c_{\text{out}}} + \sum_{c_{\text{in}}=1}^{C_{\text{in}}} \sum_{m=-1}^{1} W_{c_{\text{out}}, c_{\text{in}}, m}\,x_{c_{\text{in}}, t+m}\right)"
            )
        with c2:
            st.metric(
                "Verified Total Trainable Parameters",
                f"{info['total_parameters']:,}",
                delta="Analytical = PyTorch",
            )
            render_formatted_table(spec["layer_df"], precision=0)
        render_optional_diagram_image(
            spec["diagram_path"], "D5 Verified 1D-CNN Architecture Diagram"
        )

    with tab_lstm:
        spec = get_architecture_specification_tables("lstm", version=ver_inspect)
        info = spec["inspection"]
        render_section_header(
            f"TrafficLSTM ({ver_inspect}, Input Shape (B, 24, {info['input_size']}))"
        )
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.markdown(
                """
                **Layer-by-Layer Forward Pipeline:**
                1. **Input Sequence:** `(B, 24, F)` historical timesteps `0 .. 23`.
                2. **Recurrent Encoder:** Single-layer unidirectional `nn.LSTM(F, 64, batch_first=True)` initialized cleanly with zero states per independent window (`h_0, c_0 = 0`) → `out: (B, 24, 64)`.
                3. **Final Hidden Summary:** `out[:, -1, :]` → `(B, 64)`.
                4. **Dense Hidden:** `Linear(64, 32)` + `ReLU` → `(B, 32)`.
                5. **Regression Head:** `Linear(32, 1)` → `(B, 1)`.
                """
            )
            st.latex(
                r"\begin{aligned}"
                r"i_t &= \sigma(W_{ii}x_t + b_{ii} + W_{hi}h_{t-1} + b_{hi}), \quad "
                r"f_t = \sigma(W_{if}x_t + b_{if} + W_{hf}h_{t-1} + b_{hf}) \\"
                r"g_t &= \tanh(W_{ig}x_t + b_{ig} + W_{hg}h_{t-1} + b_{hg}), \quad "
                r"o_t = \sigma(W_{io}x_t + b_{io} + W_{ho}h_{t-1} + b_{ho}) \\"
                r"C_t &= f_t \odot C_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(C_t)"
                r"\end{aligned}"
            )
            st.warning(
                "Diagram Clarity Note: Conceptual LSTM gate diagrams and equations depict the mathematical formulation of `torch.nn.LSTM`, NOT directly extracted internal gate activation values."
            )
        with c2:
            st.metric(
                "Verified Total Trainable Parameters",
                f"{info['total_parameters']:,}",
                delta="Smallest Neural Model",
            )
            render_formatted_table(spec["layer_df"], precision=0)
        render_optional_diagram_image(spec["diagram_path"], "D5 Verified LSTM Architecture Diagram")

    with tab_cl:
        spec = get_architecture_specification_tables("cnn_lstm", version=ver_inspect)
        info = spec["inspection"]
        render_section_header(
            f"TrafficCNNLSTM Hybrid ({ver_inspect}, Input Shape (B, 24, {info['input_size']}))"
        )
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.markdown(
                """
                **Layer-by-Layer Forward Pipeline:**
                1. **Input Tensor:** `(B, 24, F)`.
                2. **Transpose 1 (Channel-First):** `(B, 24, F) -> (B, F, 24)`.
                3. **Temporal Convolution:** `Conv1d(F, 32, kernel_size=3, stride=1, padding=1)` + `ReLU` → `(B, 32, 24)` (preserves all 24 sequential positions without flattening).
                4. **Transpose 2 (Sequence-First):** `(B, 32, 24) -> (B, 24, 32)`.
                5. **Recurrent Encoder:** Unidirectional `nn.LSTM(32, 64, num_layers=1, batch_first=True)` → `(B, 24, 64)`.
                6. **Final Hidden Representation:** `out[:, -1, :]` → `(B, 64)`.
                7. **Dense Regression Head:** `Linear(64, 32) + ReLU -> Linear(32, 1)` → `(B, 1)`.
                """
            )
        with c2:
            st.metric(
                "Verified Total Trainable Parameters",
                f"{info['total_parameters']:,}",
                delta="Analytical = PyTorch",
            )
            render_formatted_table(spec["layer_df"], precision=0)
        render_optional_diagram_image(spec["diagram_path"], "D5 Verified CNN-LSTM Hybrid Diagram")

    render_section_header(
        "Verified Parameter Matrix Across All Architectures & Experimental Versions"
    )
    try:
        param_df = load_d7_metric_table("model_parameter_counts.csv")
        render_formatted_table(param_df, precision=3)
    except Exception:
        st.info(
            "Parameter matrix table (`model_parameter_counts.csv`) is optional and currently absent."
        )
