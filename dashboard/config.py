"""Central constants, palette, session state keys, and defaults for TrafficGuard dashboard."""

from __future__ import annotations

from pathlib import Path

APP_NAME = "TrafficGuard"
APP_SUBTITLE = "Intelligent Traffic Forecasting and Reliability Analysis"
ACADEMIC_TITLE = (
    "Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow "
    "Forecasting Under Temporal Sensor Outages"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PALETTE = {
    "bg_primary": "#0B1120",
    "bg_surface": "#111827",
    "bg_elevated": "#1E293B",
    "border": "#334155",
    "teal": "#14B8A6",
    "blue": "#3B82F6",
    "violet": "#8B5CF6",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "green": "#10B981",
    "slate": "#94A3B8",
    "text": "#F1F5F9",
}

ARCH_DISPLAY_NAMES = {
    "cnn": "1D-CNN",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
    "xgboost_robust": "XGBoost-Robust",
    "xgboost_standard": "XGBoost-Standard",
    "persistence": "Persistence",
    "seasonal_average": "Seasonal Average",
}

ARCH_PLOT_COLORS = {
    "cnn": "#14B8A6",
    "lstm": "#3B82F6",
    "cnn_lstm": "#8B5CF6",
    "xgboost_robust": "#10B981",
    "xgboost_standard": "#F59E0B",
    "persistence": "#94A3B8",
    "seasonal_average": "#CBD5E1",
}

VERSION_DESCRIPTIONS = {
    "V1": "Clean-only training (24 x 7 standard features)",
    "V2": "Mixed-outage training (24 x 7 standard features)",
    "V3": "Mixed-outage training + observation mask (24 x 8 features)",
    "V4": "Mixed-outage training + observation mask + normalized staleness (24 x 9 features)",
}

# Outcome-independent deterministic demonstration window index in test.npz (~mid-test span).
DEFAULT_DEMO_TEST_INDEX = 1000
DEFAULT_SEEDS = (42, 123, 2026)

PRESENTATION_SECTIONS = {
    "Standard Research Mode": {
        "speaker": None,
        "summary": "Unfiltered interactive exploration across all datasets, models, and D7 results.",
        "recommended_page": "Research Overview",
        "default_arch": None,
        "default_version": None,
        "default_pattern": None,
    },
    "Arslan — Hybrid CNN-LSTM & Robustness Simulation": {
        "speaker": "Arslan",
        "summary": (
            "Project overview, hybrid CNN-LSTM architecture, controlled sensor outage simulation, "
            "observation mask + staleness features, and V1-V4 robustness evaluation."
        ),
        "recommended_page": "Robustness Simulator",
        "default_arch": "cnn_lstm",
        "default_version": "V4",
        "default_pattern": "recent",
    },
    "Faraz — LSTM Sequential Modeling & Unseen Two-Burst": {
        "speaker": "Faraz",
        "summary": (
            "Pure sequential LSTM architecture, recurrent cell gating, unseen two-burst outage "
            "simulation, and LSTM V4 held-out generalization findings."
        ),
        "recommended_page": "Robustness Simulator",
        "default_arch": "lstm",
        "default_version": "V4",
        "default_pattern": "two_burst",
    },
    "Faria — 1D-CNN, Efficiency & Overall Conclusions": {
        "speaker": "Faria",
        "summary": (
            "1D-CNN convolutional architecture, multi-model forecasting comparison, parameter and "
            "CPU/CUDA latency trade-offs, and overall D7 validation/test conclusions."
        ),
        "recommended_page": "Model Comparison",
        "default_arch": "cnn",
        "default_version": "V3",
        "default_pattern": "recent",
    },
}
