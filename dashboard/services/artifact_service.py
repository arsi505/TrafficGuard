"""Artifact discovery, protocol fingerprint verification, and missing-file diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from trafficguard.data.download import compute_sha256
from trafficguard.utils.config import get_project_root, load_config, resolve_project_path


@dataclass(frozen=True)
class ArtifactStatus:
    """Validation status and reproduction guidance for a project artifact."""

    name: str
    path: str
    exists: bool
    required_for: str
    optional: bool
    repro_command: str
    detail: str = ""


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    """Read JSON object safely if present, otherwise return None."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(ttl=60)
def inspect_system_artifacts(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Audit datasets, manifests, locks, D7 result tables, figures, and production checkpoints."""
    root = get_project_root()
    cfg = load_config(config_path)

    raw_dir = resolve_project_path(cfg["paths"]["data_raw"], root)
    interim_dir = resolve_project_path(cfg["paths"]["data_interim"], root)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"], root)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"], root)
    predictions_dir = resolve_project_path(cfg["paths"]["predictions"], root)
    ckpt_dir = resolve_project_path(cfg["paths"]["checkpoints"], root) / "production"
    fig_dir = resolve_project_path(cfg["paths"]["figures"], root)

    specs: list[tuple[str, Path, str, bool, str]] = [
        (
            "Central Config",
            resolve_project_path(config_path, root),
            "All pages",
            False,
            "Restore configs/default.yaml from Git",
        ),
        (
            "Raw Dataset Archive",
            raw_dir / cfg["dataset"]["expected_filename"],
            "Dataset checksum verification",
            True,
            ".\\.venv\\Scripts\\python.exe scripts\\download_dataset.py",
        ),
        (
            "Raw Dataset Manifest",
            raw_dir / "dataset_manifest.json",
            "System Info & Dataset Explorer",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\download_dataset.py",
        ),
        (
            "D2 Data Audit Report",
            metrics_dir / "data_audit.json",
            "Dataset Explorer & Overview",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\audit_dataset.py",
        ),
        (
            "Interim Cleaned CSV",
            interim_dir / "traffic_cleaned.csv",
            "Dataset Explorer time series",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "D3 Preprocessing Manifest",
            processed_dir / "preprocessing_manifest.json",
            "Fingerprint & Preprocessing metadata",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "D3 Split Manifest",
            processed_dir / "split_manifest.json",
            "Dataset Explorer partitions",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "Frozen Scaler",
            processed_dir / "scaler.json",
            "Live inference & simulation",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "Historical Fallback Profiles",
            processed_dir / "historical_profiles.json",
            "Robustness causal imputation",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "Prepared Train/Val/Test NPZ",
            processed_dir / "test.npz",
            "Forecasting Lab & Simulator",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py",
        ),
        (
            "D4 Scenario Manifest",
            metrics_dir / "scenario_manifest.json",
            "Robustness Simulator",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\verify_robustness.py",
        ),
        (
            "D6 Validation Protocol Manifest",
            metrics_dir / "validation_protocol_manifest.json",
            "Checkpoint verification",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\verify_training.py",
        ),
        (
            "D7 Protocol Lock",
            metrics_dir / "experiment_protocol_lock.json",
            "Overview, System Info & Equivalence",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\run_experiments.py --lock-only",
        ),
        (
            "Validation Model Selection",
            metrics_dir / "validation_model_selection.json",
            "Default model selection",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\run_experiments.py",
        ),
        (
            "D7 Test Metrics Per Run CSV",
            metrics_dir / "test_metrics_per_run.csv",
            "Model Comparison & Analytics",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\evaluate_experiments.py",
        ),
        (
            "D7 Ablation Results CSV",
            metrics_dir / "ablation_results.csv",
            "Research Analytics",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\analyze_results.py",
        ),
        (
            "D7 Research Findings JSON",
            metrics_dir / "research_findings.json",
            "Research Overview & Analytics",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\analyze_results.py",
        ),
        (
            "D7 Verification Report",
            metrics_dir / "experiment_verification.json",
            "Integrity status badge",
            False,
            ".\\.venv\\Scripts\\python.exe scripts\\verify_experiments.py",
        ),
        (
            "D7 Prediction Manifest",
            metrics_dir / "prediction_manifest.json",
            "Archived D7 sample comparisons",
            True,
            ".\\.venv\\Scripts\\python.exe scripts\\evaluate_experiments.py",
        ),
        (
            "D7 Shared Test Context NPZ",
            predictions_dir / "test_shared_context.npz",
            "Archived D7 sample comparisons",
            True,
            ".\\.venv\\Scripts\\python.exe scripts\\evaluate_experiments.py",
        ),
        (
            "D7 Figure Manifest",
            metrics_dir / "figure_manifest.json",
            "Research figure exports",
            True,
            ".\\.venv\\Scripts\\python.exe scripts\\generate_research_figures.py",
        ),
        (
            "D5 Architecture Diagrams Dir",
            fig_dir / "architectures",
            "Architecture Explorer diagrams",
            True,
            ".\\.venv\\Scripts\\python.exe scripts\\verify_models.py",
        ),
    ]

    statuses: list[ArtifactStatus] = []
    for name, path_obj, req_for, opt, cmd in specs:
        exists = path_obj.is_dir() if path_obj.suffix == "" else path_obj.is_file()
        rel = str(path_obj.resolve().relative_to(root.resolve())).replace("\\", "/")
        statuses.append(
            ArtifactStatus(
                name=name,
                path=rel,
                exists=exists,
                required_for=req_for,
                optional=opt,
                repro_command=cmd,
            )
        )

    # Verify production neural checkpoints & XGBoost baselines count cleanly without loading weights.
    neural_ckpts = sorted(ckpt_dir.glob("*/*/seed_*/best_model.pt")) if ckpt_dir.is_dir() else []
    xgb_ckpts = (
        sorted((ckpt_dir / "baselines").glob("xgboost_*/seed_*/xgb_model.json"))
        if (ckpt_dir / "baselines").is_dir()
        else []
    )
    pred_files = (
        sorted((predictions_dir / "runs").glob("*.npz"))
        if (predictions_dir / "runs").is_dir()
        else []
    )

    # Fingerprints & cross-check
    raw_manifest = _read_json_safe(raw_dir / "dataset_manifest.json") or {}
    prep_manifest = _read_json_safe(processed_dir / "preprocessing_manifest.json") or {}
    val_proto = _read_json_safe(metrics_dir / "validation_protocol_manifest.json") or {}
    proto_lock = _read_json_safe(metrics_dir / "experiment_protocol_lock.json") or {}
    verif_report = _read_json_safe(metrics_dir / "experiment_verification.json") or {}
    scenario_manifest = _read_json_safe(metrics_dir / "scenario_manifest.json") or {}

    raw_csv_path = raw_dir / cfg["dataset"]["expected_filename"]
    expected_raw_sha = raw_manifest.get("files", {}).get("dataset", {}).get("sha256", "")
    observed_raw_sha = compute_sha256(raw_csv_path) if raw_csv_path.is_file() else ""
    raw_sha_ok = bool(expected_raw_sha and observed_raw_sha == expected_raw_sha)

    d3_fp = prep_manifest.get("scientific_fingerprint_sha256", "")
    d6_fp = val_proto.get("protocol_fingerprint", "")
    lock_d3_match = bool(d3_fp and proto_lock.get("preprocessing_fingerprint") == d3_fp)
    lock_d6_match = bool(d6_fp and proto_lock.get("validation_protocol_fingerprint") == d6_fp)

    return {
        "statuses": statuses,
        "missing_required": [s for s in statuses if not s.exists and not s.optional],
        "missing_optional": [s for s in statuses if not s.exists and s.optional],
        "counts": {
            "production_neural_checkpoints": len(neural_ckpts),
            "production_xgboost_baselines": len(xgb_ckpts),
            "saved_run_prediction_archives": len(pred_files),
            "registered_scenarios": len(scenario_manifest.get("scenarios", [])),
        },
        "fingerprints": {
            "raw_dataset_sha256_expected": expected_raw_sha,
            "raw_dataset_sha256_observed": observed_raw_sha,
            "raw_dataset_sha256_match": raw_sha_ok,
            "preprocessing_fingerprint": d3_fp,
            "validation_protocol_fingerprint": d6_fp,
            "protocol_lock_matches": lock_d3_match and lock_d6_match,
            "d7_verification_passed": bool(verif_report.get("overall_passed", False)),
            "d7_checks_passed": int(verif_report.get("checks_passed", 0)),
            "d7_checks_total": int(verif_report.get("checks_total", 0)),
        },
    }
