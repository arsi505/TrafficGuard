"""Mandatory scientific regression and integration tests for Phase D6."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from trafficguard.data.download import compute_sha256
from trafficguard.evaluation.baselines import XGBoostTrafficBaseline
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset
from trafficguard.robustness.scenarios import SCENARIO_REGISTRY
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import resolve_checkpoint_dir
from trafficguard.training.trainer import train_single_experiment
from trafficguard.training.validation import SharedValidationProtocol
from trafficguard.utils.config import load_config, resolve_project_path

pytestmark = pytest.mark.integration


def test_mandatory_scientific_isolation_and_validation_protocol() -> None:
    """Verify D6 regression rules 1-13: test isolation, shared validation, parity, & integrity."""
    # 1. Training/validation must reject 'test' split
    with pytest.raises(ValueError, match="test-data isolation"):
        train_single_experiment("cnn", "v4", 42, mode="pilot", train_split="test")
    with pytest.raises(ValueError, match="test-data isolation"):
        train_single_experiment("cnn", "v4", 42, mode="pilot", val_split="test")

    # 2, 3, 4, 5, 7, 8: Fixed shared validation protocol parity across versions & instances
    vp_a = SharedValidationProtocol.from_config()
    vp_b = SharedValidationProtocol.from_config()
    assert vp_a.protocol_fingerprint == vp_b.protocol_fingerprint
    assert vp_a.mixed_masks_sha256 == vp_b.mixed_masks_sha256
    assert vp_a.n_samples == 7541

    # Held-out two_burst scenarios strictly excluded from validation protocol
    for sid in vp_a.assigned_scenario_ids:
        assert not SCENARIO_REGISTRY[sid].is_held_out

    # V1-V4 share identical first 7 validation channels and targets
    x_v1, y_v1 = vp_a.get_tensor_dataset("V1", "mixed").tensors
    x_v2, y_v2 = vp_a.get_tensor_dataset("V2", "mixed").tensors
    x_v3, y_v3 = vp_a.get_tensor_dataset("V3", "mixed").tensors
    x_v4, y_v4 = vp_a.get_tensor_dataset("V4", "mixed").tensors
    assert torch.equal(x_v1, x_v2)
    assert torch.equal(x_v1, x_v3[:, :, :7])
    assert torch.equal(x_v1, x_v4[:, :, :7])
    assert torch.equal(y_v1, y_v2) and torch.equal(y_v1, y_v3) and torch.equal(y_v1, y_v4)

    # 6. V2-V4 share identical training augmentation schedules for same (seed, epoch)
    tr_v2 = TrafficGuardRobustDataset.from_config(
        "train", "V2", mode="train", experiment_seed=42, epoch=1
    )
    tr_v4 = TrafficGuardRobustDataset.from_config(
        "train", "V4", mode="train", experiment_seed=42, epoch=1
    )
    assert np.array_equal(tr_v2.observation_masks, tr_v4.observation_masks)

    # 12. Original dataset & D3/D4 artifacts remain unchanged
    cfg = load_config()
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    assert (
        compute_sha256(raw_path)
        == "0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07"
    )
    prep = json.loads(
        (
            resolve_project_path(cfg["paths"]["data_processed"]) / "preprocessing_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        prep["scientific_fingerprint_sha256"]
        == "464679c47e167877d4225d8f83dbcd082e2a916ea1859b5af7e52be0371d402b"
    )


def test_pilot_artifacts_completed_run_protection_and_registry() -> None:
    """Verify D6 pilot outputs, completed-run skip, baseline pilots, and 36-run registry."""
    cfg = load_config()
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    ver = json.loads((metrics_dir / "training_verification.json").read_text(encoding="utf-8"))
    assert ver["all_checks_passed"] is True
    assert ver["interruption_recovery_verification"]["passed"] is True
    assert ver["cpu_training_smoke"]["passed"] is True

    # Completed-run protection: re-calling a completed pilot run skips retraining cleanly
    pilot_res = train_single_experiment(
        architecture="cnn_lstm",
        version="V4",
        seed=42,
        mode="pilot",
        config_overrides={"training": {"max_epochs": 2}},
    )
    assert pilot_res["skipped_already_completed"] is True
    assert pilot_res["manifest"].status == "completed"

    # Pilot & production checkpoint paths remain isolated
    pilot_dir = resolve_checkpoint_dir("cnn_lstm", "V4", 42, mode="pilot")
    prod_dir = resolve_checkpoint_dir("cnn_lstm", "V4", 42, mode="production")
    assert pilot_dir != prod_dir
    best_payload = load_verified_checkpoint(
        pilot_dir / "best_model.pt",
        expected_architecture="cnn_lstm",
        expected_version="V4",
        expected_seed=42,
    )
    assert best_payload["best_epoch"] in {0, 1}

    # Verify pilot XGBoost models reload cleanly
    xgb_dir = (
        resolve_project_path(cfg["paths"]["checkpoints"])
        / "pilot"
        / "baselines"
        / "xgboost_robust"
        / "seed_42"
    )
    xgb_loaded = XGBoostTrafficBaseline.load(xgb_dir)
    assert xgb_loaded.is_fitted is True

    # Verify experiment registry counts (36 neural + 8 baseline, 756 + 168 evals)
    reg = json.loads((metrics_dir / "experiment_registry.json").read_text(encoding="utf-8"))
    assert reg["counts"]["neural_runs"] == 36
    assert reg["counts"]["baseline_definitions"] == 8
    assert reg["counts"]["neural_primary_evaluations"] == 612
    assert reg["counts"]["neural_held_out_evaluations"] == 144
    assert reg["counts"]["neural_total_evaluations"] == 756
    assert reg["counts"]["baseline_total_evaluations"] == 168
