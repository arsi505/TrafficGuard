"""Production-only model index, validation-winner resolution, and bounded safe checkpoint cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from trafficguard.models.base import TrafficForecastModel
from trafficguard.models.factory import build_model_from_metadata
from trafficguard.models.inspection import count_parameters
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import (
    RunManifest,
    resolve_checkpoint_dir,
    to_project_relative,
)
from trafficguard.utils.config import load_config, resolve_project_path


@st.cache_data(ttl=120)
def get_validation_selected_default(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Return pre-test validation-selected default (architecture, version, seed) from D7 manifest."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    sel_path = metrics_dir / "validation_model_selection.json"
    if not sel_path.is_file():
        return {"architecture": "cnn", "version": "V3", "seed": 2026, "from_manifest": False}

    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    best_single = sel.get("selected_single_run", {})
    fam = sel.get("selected_family", {})
    arch = str(fam.get("architecture", best_single.get("architecture", "cnn"))).lower()
    ver = str(fam.get("version", best_single.get("version", "V3"))).upper()

    # Use best validation seed within selected family (never selected using test data).
    seed = 2026
    if (
        best_single.get("architecture") == arch
        and str(best_single.get("version", "")).upper() == ver
    ):
        seed = int(best_single.get("seed", 2026))
    return {
        "architecture": arch,
        "version": ver,
        "seed": seed,
        "val_mixed_mae_mean": float(fam.get("val_mixed_mae_mean", 0.0)),
        "from_manifest": True,
    }


def resolve_production_checkpoint_path(
    architecture: str,
    version: str,
    seed: int,
    config_path: str = "configs/default.yaml",
) -> Path:
    """Resolve and strictly enforce a production-only checkpoint path (rejects pilot paths)."""
    cfg = load_config(config_path)
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"])
    ckpt_dir = resolve_checkpoint_dir(
        architecture=architecture,
        version=version,
        seed=int(seed),
        mode="production",
        checkpoints_root=ckpt_root,
    )
    if "pilot" in ckpt_dir.parts:
        raise ValueError(f"Refusing non-production checkpoint path: {ckpt_dir}")
    return ckpt_dir / "best_model.pt"


def list_available_production_models(
    config_path: str = "configs/default.yaml",
) -> list[dict[str, Any]]:
    """Index available production neural checkpoints cleanly without loading tensor weights."""
    cfg = load_config(config_path)
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"]) / "production"
    rows: list[dict[str, Any]] = []
    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver in ("V1", "V2", "V3", "V4"):
            for seed in (42, 123, 2026):
                d = ckpt_root / arch / ver / f"seed_{seed}"
                best_p = d / "best_model.pt"
                man_p = d / "run_manifest.json"
                if best_p.is_file() and man_p.is_file():
                    man = RunManifest.load(man_p)
                    if man.mode == "production" and man.status == "completed":
                        rows.append(
                            {
                                "architecture": man.architecture,
                                "version": man.version,
                                "seed": int(man.seed),
                                "run_id": man.run_id,
                                "best_epoch": man.best_epoch,
                                "completed_epochs": man.completed_epochs,
                                "best_val_mixed_mae": man.best_val_mixed_mae,
                                "best_val_clean_mae": man.best_val_clean_mae,
                                "early_stopped": man.early_stopped,
                                "checkpoint_path": str(best_p),
                            }
                        )
    return rows


@st.cache_resource(max_entries=6)
def load_production_model_cached(
    architecture: str,
    version: str,
    seed: int,
    device_str: str = "cpu",
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Load, verify, and cache at most 6 production neural models simultaneously."""
    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    prep_fp = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )["scientific_fingerprint_sha256"]
    val_fp = json.loads(
        (metrics_dir / "validation_protocol_manifest.json").read_text(encoding="utf-8")
    )["protocol_fingerprint"]

    ckpt_path = resolve_production_checkpoint_path(
        architecture=architecture, version=version, seed=seed, config_path=config_path
    )
    spec = get_version_spec(version.upper())
    payload = load_verified_checkpoint(
        checkpoint_path=ckpt_path,
        expected_architecture=architecture.lower(),
        expected_version=version.upper(),
        expected_feature_names=spec.feature_names,
        expected_preprocessing_fingerprint=prep_fp,
        expected_validation_fingerprint=val_fp,
        expected_seed=int(seed),
    )
    if payload.get("mode") != "production":
        raise ValueError(
            f"Checkpoint mode {payload.get('mode')!r} rejected; expected 'production'."
        )

    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    model: TrafficForecastModel = build_model_from_metadata(payload["architecture_config"]).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    param_info = count_parameters(model)

    man = RunManifest.load(ckpt_path.parent / "run_manifest.json")
    return {
        "model": model,
        "device": dev,
        "run_id": man.run_id,
        "architecture": man.architecture,
        "version": man.version,
        "seed": int(man.seed),
        "best_epoch": int(payload["best_epoch"]),
        "best_val_mixed_mae": float(payload["best_val_mixed_mae"]),
        "best_val_clean_mae": float(payload["best_val_clean_mae"]),
        "parameter_count": int(param_info["total_parameters"]),
        "architecture_config": payload["architecture_config"],
        "preprocessing_fingerprint": payload["preprocessing_fingerprint"],
        "validation_protocol_fingerprint": payload["validation_protocol_fingerprint"],
        "checkpoint_path": to_project_relative(ckpt_path),
        "checkpoint_size_kb": ckpt_path.stat().st_size / 1024.0,
    }


@st.cache_data
def load_production_run_history(
    architecture: str,
    version: str,
    seed: int,
    config_path: str = "configs/default.yaml",
) -> pd.DataFrame:
    """Load epoch-wise production training history CSV for a specific (arch, version, seed)."""
    ckpt_path = resolve_production_checkpoint_path(architecture, version, seed, config_path)
    hist_csv = ckpt_path.parent / "history.csv"
    if not hist_csv.is_file():
        raise FileNotFoundError(f"Training history CSV not found: {hist_csv}")
    return pd.read_csv(hist_csv)


def is_cuda_usable() -> bool:
    """Return True only when a CUDA device actually executes a tensor operation."""
    if not torch.cuda.is_available():
        return False
    try:
        x = torch.zeros(1, device="cuda:0")
        _ = (x + 1.0).item()
        return True
    except RuntimeError:
        return False
