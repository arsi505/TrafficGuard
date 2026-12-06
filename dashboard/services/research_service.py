"""Cached access to verified Phase D7 experiment tables, findings, benchmarks, and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from trafficguard.utils.config import load_config, resolve_project_path


def _metrics_dir(config_path: str = "configs/default.yaml") -> Path:
    cfg = load_config(config_path)
    return resolve_project_path(cfg["paths"]["metrics"])


@st.cache_data
def load_research_findings(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Load D7 research_findings.json, validation_model_selection.json, and lock summary."""
    mdir = _metrics_dir(config_path)
    return {
        "findings": json.loads((mdir / "research_findings.json").read_text(encoding="utf-8")),
        "validation_selection": json.loads(
            (mdir / "validation_model_selection.json").read_text(encoding="utf-8")
        ),
        "protocol_lock": json.loads(
            (mdir / "experiment_protocol_lock.json").read_text(encoding="utf-8")
        ),
        "verification": json.loads(
            (mdir / "experiment_verification.json").read_text(encoding="utf-8")
        ),
        "figure_manifest": json.loads((mdir / "figure_manifest.json").read_text(encoding="utf-8")),
    }


@st.cache_data
def load_d7_metric_table(
    table_name: str, config_path: str = "configs/default.yaml"
) -> pd.DataFrame:
    """Load one immutable D7 CSV table by canonical filename."""
    allowed = {
        "production_training_summary.csv",
        "test_metrics_per_run.csv",
        "test_metrics_aggregated.csv",
        "test_macro_summary.csv",
        "robustness_degradation.csv",
        "outage_position_analysis.csv",
        "severity_analysis.csv",
        "held_out_generalization.csv",
        "ablation_results.csv",
        "baseline_comparison.csv",
        "error_analysis.csv",
        "trained_model_benchmark.csv",
        "model_parameter_counts.csv",
    }
    if table_name not in allowed:
        raise ValueError(f"Unsupported metric table {table_name!r}.")
    path = _metrics_dir(config_path) / table_name
    if not path.is_file():
        raise FileNotFoundError(f"Required D7 metric table not found: {path}")
    return pd.read_csv(path)


def filter_comparison_results(
    df: pd.DataFrame,
    architectures: list[str] | None = None,
    versions: list[str] | None = None,
    pattern_families: list[str] | None = None,
    severities: list[int] | None = None,
    condition_scope: str = "All Scenarios (21)",
) -> pd.DataFrame:
    """Filter per-run or seed-aggregated test evaluation tables cleanly."""
    out = df.copy()
    if architectures:
        out = out[out["architecture"].isin(architectures)]
    if versions:
        out = out[out["version"].isin(versions)]
    if pattern_families:
        out = out[out["pattern"].isin(pattern_families)]
    if severities:
        out = out[out["missing_count"].isin(severities)]

    if condition_scope == "Clean Only (k=0)":
        out = out[out["scenario_id"] == "clean"]
    elif condition_scope == "Primary Outages Only (16)":
        out = out[(~out["is_held_out"]) & (out["scenario_id"] != "clean")]
    elif condition_scope == "Primary Conditions (17)":
        out = out[~out["is_held_out"]]
    elif condition_scope == "Held-Out Two-Burst Only (4)":
        out = out[out["is_held_out"]]
    return out.reset_index(drop=True)
