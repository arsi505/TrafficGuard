"""Synchronized cross-page Streamlit selectors for models, windows, and outage scenarios."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.config import (
    ARCH_DISPLAY_NAMES,
    DEFAULT_DEMO_TEST_INDEX,
    DEFAULT_SEEDS,
    PALETTE,
    VERSION_DESCRIPTIONS,
)
from dashboard.services.dataset_service import get_partition_window_index_table
from dashboard.services.model_service import get_validation_selected_default, is_cuda_usable
from dashboard.services.robustness_service import list_supported_patterns_and_counts


def ensure_session_defaults() -> None:
    """Initialize cross-page session state using pre-test validation-selected defaults."""
    if "tg_initialized" in st.session_state:
        return
    val_def = get_validation_selected_default()
    st.session_state["selected_arch"] = val_def["architecture"]
    st.session_state["selected_version"] = val_def["version"]
    st.session_state["selected_seed"] = int(val_def["seed"])
    st.session_state["selected_partition"] = "test"
    st.session_state["selected_window_idx"] = DEFAULT_DEMO_TEST_INDEX
    st.session_state["selected_pattern"] = "recent"
    st.session_state["selected_missing_count"] = 6
    st.session_state["selected_sim_mode"] = "reproduce_d7"
    st.session_state["selected_custom_seed"] = 2026
    st.session_state["selected_device"] = "cpu"
    st.session_state["presentation_mode"] = "Standard Research Mode"
    st.session_state["tg_initialized"] = True


def render_model_selector(key_prefix: str = "model") -> tuple[str, str, int, str]:
    """Render Architecture, Version, Seed, and Device controls synchronized across pages."""
    ensure_session_defaults()
    arch_choices = ["cnn", "lstm", "cnn_lstm"]
    ver_choices = ["V1", "V2", "V3", "V4"]
    seed_choices = list(DEFAULT_SEEDS)
    dev_choices = ["cpu"] + (["cuda:0"] if is_cuda_usable() else [])

    cols = st.columns(4)
    with cols[0]:
        arch = st.selectbox(
            "Neural Architecture",
            options=arch_choices,
            index=arch_choices.index(st.session_state["selected_arch"]),
            format_func=lambda a: ARCH_DISPLAY_NAMES.get(a, a),
            key=f"{key_prefix}_arch",
        )
    with cols[1]:
        ver = st.selectbox(
            "Experimental Version",
            options=ver_choices,
            index=ver_choices.index(st.session_state["selected_version"]),
            help=VERSION_DESCRIPTIONS.get(st.session_state["selected_version"], ""),
            key=f"{key_prefix}_ver",
        )
    with cols[2]:
        seed = int(
            st.selectbox(
                "Training Seed",
                options=seed_choices,
                index=seed_choices.index(int(st.session_state["selected_seed"])),
                key=f"{key_prefix}_seed",
            )
        )
    with cols[3]:
        curr_dev = st.session_state["selected_device"]
        if curr_dev not in dev_choices:
            curr_dev = "cpu"
        dev = st.selectbox(
            "Inference Device",
            options=dev_choices,
            index=dev_choices.index(curr_dev),
            help="CPU is default for single-sample low-latency responsiveness; CUDA available when GTX 1650 is ready.",
            key=f"{key_prefix}_device",
        )

    st.session_state["selected_arch"] = arch
    st.session_state["selected_version"] = ver
    st.session_state["selected_seed"] = seed
    st.session_state["selected_device"] = dev
    return arch, ver, seed, dev


def render_window_selector(key_prefix: str = "win") -> tuple[str, int]:
    """Render genuine chronological partition & window selector (by index or timestamp)."""
    ensure_session_defaults()
    part_choices = ["test", "validation", "train"]
    c1, c2, c3 = st.columns([1.1, 1.3, 2.0])
    with c1:
        partition = st.selectbox(
            "Dataset Partition",
            options=part_choices,
            index=part_choices.index(st.session_state["selected_partition"]),
            key=f"{key_prefix}_part",
        )
    st.session_state["selected_partition"] = partition

    idx_df = get_partition_window_index_table(partition)
    n_win = len(idx_df)
    default_idx = int(st.session_state["selected_window_idx"])
    if default_idx >= n_win or default_idx < 0:
        default_idx = min(DEFAULT_DEMO_TEST_INDEX, n_win - 1)

    with c2:
        preset = st.selectbox(
            "Window Selection Helper",
            options=[
                "Custom Index / Timestamp",
                "Demo Window (Mid-Partition)",
                "Peak Commute Target (>=5500 v/h)",
                "Holiday Target (if available)",
            ],
            key=f"{key_prefix}_preset",
        )
    target_idx = default_idx
    if preset == "Demo Window (Mid-Partition)":
        target_idx = min(DEFAULT_DEMO_TEST_INDEX, n_win - 1) if partition == "test" else n_win // 2
    elif preset == "Peak Commute Target (>=5500 v/h)":
        high_rows = idx_df[idx_df["y_raw"] >= 5500.0]
        if not high_rows.empty:
            target_idx = int(high_rows["window_idx"].iloc[min(5, len(high_rows) - 1)])
    elif preset == "Holiday Target (if available)":
        # Deterministic lookup by known holiday date rather than model outcome.
        hol_rows = idx_df[
            idx_df["target_timestamp"]
            .dt.strftime("%m-%d")
            .isin(["11-23", "12-25", "01-01", "07-04"])
        ]
        if not hol_rows.empty:
            target_idx = int(hol_rows["window_idx"].iloc[0])

    with c3:
        selected_idx = int(
            st.number_input(
                f"Historical Window Index (0 to {n_win - 1})",
                min_value=0,
                max_value=n_win - 1,
                value=target_idx,
                step=1,
                key=f"{key_prefix}_idx_{partition}_{preset}",
            )
        )
    st.session_state["selected_window_idx"] = selected_idx
    row = idx_df.iloc[selected_idx]
    st.caption(
        f"Selected **sample_id={int(row['sample_id'])}** | "
        f"History starts `{row['window_start']}` → Target `{row['target_label']}` | "
        f"Actual target: **{row['y_raw']:.0f} vehicles/hour**"
    )
    return partition, selected_idx


def render_scenario_selector(key_prefix: str = "scen") -> dict[str, Any]:
    """Render Reproduce-D7 vs Interactive simulation mode, outage pattern, and severity controls."""
    ensure_session_defaults()
    meta = list_supported_patterns_and_counts()

    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1.0, 1.0])
    with c1:
        mode_lbl = st.radio(
            "Simulation Mode",
            options=["Reproduce D7 Experiment", "Interactive Simulation"],
            index=0 if st.session_state["selected_sim_mode"] == "reproduce_d7" else 1,
            horizontal=True,
            key=f"{key_prefix}_mode",
        )
        sim_mode = "reproduce_d7" if mode_lbl == "Reproduce D7 Experiment" else "interactive"

    with c2:
        pattern = st.selectbox(
            "Outage Pattern",
            options=meta["all_patterns"],
            index=meta["all_patterns"].index(st.session_state["selected_pattern"]),
            format_func=lambda p: (
                f"{p} (Held-Out Unseen)" if p == "two_burst" else p.replace("_", " ").title()
            ),
            key=f"{key_prefix}_pat",
        )

    with c3:
        if pattern == "clean":
            missing_count = 0
            st.selectbox(
                "Missing Count (k)", options=[0], disabled=True, key=f"{key_prefix}_k_clean"
            )
        else:
            valid_k = [3, 6, 9, 12]
            curr_k = int(st.session_state["selected_missing_count"])
            if curr_k not in valid_k:
                curr_k = 6
            missing_count = int(
                st.selectbox(
                    "Missing Hours (k)",
                    options=valid_k,
                    index=valid_k.index(curr_k),
                    format_func=lambda k: f"{k}h ({k / 24.0 * 100:.1f}%)",
                    key=f"{key_prefix}_k",
                )
            )

    with c4:
        if sim_mode == "reproduce_d7":
            custom_seed = 2026
            st.number_input(
                "Evaluation Seed (Frozen)",
                value=2026,
                disabled=True,
                key=f"{key_prefix}_seed_frozen",
            )
        else:
            custom_seed = int(
                st.number_input(
                    "Interactive Mask Seed",
                    min_value=1,
                    max_value=999999,
                    value=int(st.session_state["selected_custom_seed"]),
                    step=1,
                    help="Used for stochastic patterns (random, two_burst); deterministic position patterns stay fixed.",
                    key=f"{key_prefix}_seed_custom",
                )
            )
            st.session_state["selected_custom_seed"] = custom_seed

    st.session_state["selected_sim_mode"] = sim_mode
    st.session_state["selected_pattern"] = pattern
    if pattern != "clean":
        st.session_state["selected_missing_count"] = missing_count

    if sim_mode == "interactive":
        st.markdown(
            f'<span style="color:{PALETTE["amber"]};font-size:0.85rem;">'
            "Interactive simulation mode — results are live custom demonstrations and are NOT written to frozen D7 tables."
            "</span>",
            unsafe_allow_html=True,
        )

    return {
        "simulation_mode": sim_mode,
        "pattern": pattern,
        "missing_count": missing_count,
        "custom_seed": custom_seed,
    }
