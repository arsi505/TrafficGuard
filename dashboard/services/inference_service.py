"""Live PyTorch single-sample and cross-architecture inference plus archived D7 comparison."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from dashboard.services.dataset_service import load_frozen_scaler_and_profiles
from dashboard.services.model_service import load_production_model_cached
from trafficguard.evaluation.result_store import load_run_predictions, load_test_shared_context
from trafficguard.utils.config import load_config, resolve_project_path


def run_live_single_inference(
    model_input_2d: np.ndarray,
    target_raw: float,
    architecture: str,
    version: str,
    seed: int,
    device_str: str = "cpu",
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Execute genuine PyTorch forward pass in inference_mode and inverse-transform to vehicles/h."""
    bundle = load_production_model_cached(
        architecture=architecture,
        version=version,
        seed=int(seed),
        device_str=device_str,
        config_path=config_path,
    )
    scaler, _ = load_frozen_scaler_and_profiles(config_path)
    model = bundle["model"]
    dev: torch.device = bundle["device"]

    arr = np.asarray(model_input_2d, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input (24, F); got {arr.shape}.")
    batch = np.expand_dims(arr, axis=0)  # (1, 24, F)
    x_tensor = torch.from_numpy(batch).to(dev)

    model.eval()
    t0 = time.perf_counter()
    with torch.inference_mode():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        out_norm = model(x_tensor)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_norm_val = float(out_norm.detach().cpu().numpy().reshape(-1)[0])
    if not np.isfinite(pred_norm_val):
        raise ValueError("Live inference returned non-finite output.")
    pred_raw = float(scaler.inverse_transform(np.array([pred_norm_val], dtype=np.float64))[0])
    signed_err = pred_raw - float(target_raw)
    abs_err = abs(signed_err)

    return {
        "architecture": bundle["architecture"],
        "version": bundle["version"],
        "seed": bundle["seed"],
        "run_id": bundle["run_id"],
        "device_used": str(dev),
        "best_epoch": bundle["best_epoch"],
        "best_val_mixed_mae": bundle["best_val_mixed_mae"],
        "parameter_count": bundle["parameter_count"],
        "checkpoint_path": bundle["checkpoint_path"],
        "predicted_normalized": pred_norm_val,
        "predicted_raw": pred_raw,
        "actual_raw": float(target_raw),
        "signed_error": signed_err,
        "abs_error": abs_err,
        "latency_ms": float(latency_ms),
    }


def run_multi_architecture_live_comparison(
    inputs_by_version: dict[str, np.ndarray],
    target_raw: float,
    version: str,
    seed: int,
    device_str: str = "cpu",
    architectures: tuple[str, ...] = ("cnn", "lstm", "cnn_lstm"),
    config_path: str = "configs/default.yaml",
) -> pd.DataFrame:
    """Execute genuine live inference across all selected neural architectures for one window."""
    if version not in inputs_by_version:
        raise KeyError(f"Prepared input missing for version {version!r}.")
    rows = []
    for arch in architectures:
        res = run_live_single_inference(
            model_input_2d=inputs_by_version[version],
            target_raw=target_raw,
            architecture=arch,
            version=version,
            seed=seed,
            device_str=device_str,
            config_path=config_path,
        )
        rows.append(res)
    return pd.DataFrame(rows)


def lookup_archived_d7_prediction(
    run_id: str,
    scenario_id: str,
    test_window_idx: int,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any] | None:
    """Retrieve one archived D7 prediction for exact equivalence / diagnostic comparison."""
    cfg = load_config(config_path)
    p_dir = resolve_project_path(cfg["paths"]["predictions"])
    shared_p = p_dir / "test_shared_context.npz"
    run_p = p_dir / "runs" / f"{run_id}.npz"
    if not shared_p.is_file() or not run_p.is_file():
        return None

    shared = load_test_shared_context(predictions_dir=p_dir, config_path=config_path)
    loaded = load_run_predictions(run_id=run_id, scenario_id=scenario_id, predictions_dir=p_dir)
    if test_window_idx < 0 or test_window_idx >= len(shared["y_true_raw"]):
        raise IndexError(f"test_window_idx {test_window_idx} out of range.")

    pred_raw = float(loaded["y_pred_raw"][test_window_idx])
    actual_raw = float(shared["y_true_raw"][test_window_idx])
    return {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "sample_id": int(shared["sample_ids"][test_window_idx]),
        "archived_pred_raw": pred_raw,
        "archived_actual_raw": actual_raw,
        "archived_abs_error": abs(pred_raw - actual_raw),
        "archived_signed_error": pred_raw - actual_raw,
    }
