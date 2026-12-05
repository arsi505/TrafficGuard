"""Unified test-set evaluator across all 36 neural runs, 8 baselines, and 21 scenarios."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from trafficguard.data.dataset import TrafficGuardWindowDataset, resolve_pin_memory
from trafficguard.data.download import compute_sha256
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.evaluation.baselines import (
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
)
from trafficguard.evaluation.experiment_runner import _verify_protocol_lock_matches
from trafficguard.evaluation.metrics import compute_regression_metrics
from trafficguard.evaluation.prediction import predict_pytorch_model
from trafficguard.evaluation.result_store import (
    save_run_predictions,
    save_test_shared_context,
    write_prediction_manifest,
)
from trafficguard.models.factory import build_model_from_metadata
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    generate_evaluation_masks,
    mask_array_sha256,
)
from trafficguard.robustness.simulator import simulate_batch_vectorized
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.device import resolve_device
from trafficguard.training.experiment import (
    RunManifest,
    generate_experiment_registry,
    resolve_checkpoint_dir,
    to_project_relative,
)
from trafficguard.utils.config import load_config, resolve_project_path

logger = logging.getLogger(__name__)


def _verify_all_models_before_test(
    registry: dict[str, Any],
    lock: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load/verify metadata for all 36 neural best_model.pt and 6 XGBoost checkpoints."""
    prep_fp = lock["preprocessing_fingerprint"]
    val_fp = lock["validation_protocol_fingerprint"]
    expected_trees = int(cfg["baselines"]["xgboost"]["n_estimators"])
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"])

    verified_neural: list[dict[str, Any]] = []
    for entry in registry["neural_runs"]:
        arch = str(entry["architecture"])
        ver = str(entry["version"])
        seed = int(entry["seed"])
        ckpt_dir = resolve_checkpoint_dir(arch, ver, seed, mode="production")
        best_ckpt = ckpt_dir / "best_model.pt"
        manifest_path = ckpt_dir / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"RunManifest missing for {arch} {ver} seed={seed}: {manifest_path}"
            )
        man = RunManifest.load(manifest_path)
        if man.status != "completed":
            raise ValueError(f"Run {man.run_id} status is {man.status!r}, expected 'completed'.")
        spec = get_version_spec(ver)
        payload = load_verified_checkpoint(
            checkpoint_path=best_ckpt,
            expected_architecture=arch,
            expected_version=ver,
            expected_feature_names=spec.feature_names,
            expected_preprocessing_fingerprint=prep_fp,
            expected_validation_fingerprint=val_fp,
            expected_seed=seed,
        )
        verified_neural.append(
            {
                **entry,
                "run_id": man.run_id,
                "best_checkpoint_path": best_ckpt,
                "architecture_config": payload["architecture_config"],
                "best_epoch": int(payload["best_epoch"]),
                "best_val_mixed_mae": float(payload["best_val_mixed_mae"]),
            }
        )

    verified_xgb: list[dict[str, Any]] = []
    for entry in registry["baseline_runs"]:
        if not entry["requires_training"]:
            continue
        b_name = str(entry["baseline"])
        seed = int(entry["seed"])
        model_dir = ckpt_root / "production" / "baselines" / b_name / f"seed_{seed}"
        meta_path = model_dir / "xgb_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Production XGBoost metadata missing: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("preprocessing_fingerprint") != prep_fp:
            raise ValueError(f"XGBoost preprocessing fingerprint mismatch at {model_dir}")
        if int(meta.get("hyperparameters", {}).get("n_estimators", -1)) != expected_trees:
            raise ValueError(f"XGBoost n_estimators mismatch at {model_dir}")
        verified_xgb.append({**entry, "model_dir": model_dir})

    return verified_neural, verified_xgb


def evaluate_all_production_experiments(
    config_path: str | Path = "configs/default.yaml",
    device_override: str | None = None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate all 36 neural runs + 8 baselines across all 21 test scenarios."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    predictions_dir = resolve_project_path(cfg["paths"]["predictions"])

    lock_path = metrics_dir / "experiment_protocol_lock.json"
    lock = _verify_protocol_lock_matches(lock_path=lock_path, config_path=config_path)

    val_selection_path = metrics_dir / "validation_model_selection.json"
    if not val_selection_path.is_file():
        raise FileNotFoundError(
            "validation_model_selection.json must be recorded prior to formal test evaluation."
        )

    registry = generate_experiment_registry(config_path=config_path)
    verified_neural, verified_xgb = _verify_all_models_before_test(registry, lock, cfg)
    if len(verified_neural) != 36 or len(verified_xgb) != 6:
        raise ValueError(
            f"Expected 36 neural and 6 XGBoost checkpoints; got {len(verified_neural)} and {len(verified_xgb)}."
        )

    device_spec = device_override or str(cfg["training"].get("device", "auto"))
    device = resolve_device(device_spec)
    eval_seed = int(cfg["robustness"]["evaluation_seed"])
    seq_len = int(cfg["forecasting"]["sequence_length"])

    # Load frozen test partition, scaler, and training-only historical profiles.
    test_base = TrafficGuardWindowDataset(
        processed_dir / "test.npz",
        expected_sequence_length=seq_len,
        expected_num_features=7,
    )
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
    n_test = len(test_base)
    if n_test != 7662:
        raise ValueError(f"Expected 7662 test samples; got {n_test}.")

    y_true_raw = test_base.y_raw.reshape(-1).astype(np.float64)
    y_true_norm = test_base.y.numpy().reshape(-1).astype(np.float64)
    calendar_tensor = test_base.X[:, :, 1:].numpy().astype(np.float32, copy=True)
    fallback_matrix = fallback.precompute_window_fallbacks(
        test_base.window_start_timestamps, sequence_length=seq_len
    )

    shared_ctx_path = save_test_shared_context(
        predictions_dir=predictions_dir,
        sample_ids=test_base.sample_ids,
        target_timestamps=test_base.target_timestamps,
        y_true_raw=y_true_raw,
        y_true_norm=y_true_norm,
    )

    # Load all models into an indexed list (keep neural weights on CPU until evaluated if VRAM is tight,
    # or move one model at a time across the 21 scenarios: iterating outer loop = models is fastest
    # if scenario tensors fit or outer loop = scenarios and move light models? Wait:
    # 36 models fit trivially or 1 model at a time on GPU; building test tensors once per scenario
    # avoids repeating simulate_batch_vectorized 36x! Let's check:
    # Precomputing V4 inputs (7662, 24, 9) float32 is only 6.6 MB per scenario * 21 = 139 MB RAM!
    # Wait: let's verify V1/V2/V3/V4 slice equivalence cleanly by running simulate_batch_vectorized
    # for V4 (which yields 9 cols), V3 (first 8 cols), V1/V2 (first 7 cols) OR computing per-version
    # per-scenario in ~0.05s! Total 21 scenarios * 3 versions is ~3 seconds and 100% explicit!).

    scenario_list = list(SCENARIO_REGISTRY.values())
    scenario_ids = [sc.scenario_id for sc in scenario_list]
    n_scenarios = len(scenario_list)
    pin_mem = resolve_pin_memory(str(device))

    # Build deterministic scenario cache in host RAM (~420 MB across V1/V3/V4 for 21 scenarios).
    logger.info("Preparing deterministic test feature tensors across %d scenarios...", n_scenarios)
    scenario_cache: list[dict[str, Any]] = []
    for sc in scenario_list:
        masks = generate_evaluation_masks(
            partition="test",
            sample_ids=test_base.sample_ids,
            scenario=sc,
            eval_seed=eval_seed,
            sequence_length=seq_len,
        )
        m_hash = mask_array_sha256(masks)
        x_v1, _, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=test_base.traffic_raw,
            calendar_tensor=calendar_tensor,
            masks=masks,
            fallback_matrix=fallback_matrix,
            scaler=scaler,
            version="V1",
        )
        x_v3, _, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=test_base.traffic_raw,
            calendar_tensor=calendar_tensor,
            masks=masks,
            fallback_matrix=fallback_matrix,
            scaler=scaler,
            version="V3",
        )
        x_v4, corr_raw, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=test_base.traffic_raw,
            calendar_tensor=calendar_tensor,
            masks=masks,
            fallback_matrix=fallback_matrix,
            scaler=scaler,
            version="V4",
        )
        # V2 uses the exact same 7 features as V1 in deterministic evaluation mode.
        if not np.allclose(x_v1, x_v4[:, :, :7], atol=0.0, rtol=0.0):
            raise AssertionError(f"V1 vs V4[:7] mismatch on scenario {sc.scenario_id}.")
        if not np.allclose(x_v3, x_v4[:, :, :8], atol=0.0, rtol=0.0):
            raise AssertionError(f"V3 vs V4[:8] mismatch on scenario {sc.scenario_id}.")

        scenario_cache.append(
            {
                "scenario": sc,
                "masks": masks,
                "mask_sha256": m_hash,
                "corrupted_traffic_raw": corr_raw,
                "inputs_by_version": {
                    "V1": torch.from_numpy(x_v1),
                    "V2": torch.from_numpy(x_v1),
                    "V3": torch.from_numpy(x_v3),
                    "V4": torch.from_numpy(x_v4),
                },
            }
        )

    metric_rows: list[dict[str, Any]] = []
    prediction_manifest_runs: list[dict[str, Any]] = []
    y_norm_tensor = test_base.y.clone()

    # 1. Evaluate all 36 neural runs cleanly (one model moved to device at a time).
    for idx, entry in enumerate(verified_neural, start=1):
        rid = str(entry["run_id"])
        arch = str(entry["architecture"])
        ver = str(entry["version"])
        seed = int(entry["seed"])
        logger.info("[%d/36] Evaluating neural run %s (%s %s seed=%d)", idx, rid, arch, ver, seed)

        ckpt_payload = load_verified_checkpoint(entry["best_checkpoint_path"])
        model = build_model_from_metadata(ckpt_payload["architecture_config"]).to(device)
        model.load_state_dict(ckpt_payload["model_state_dict"])
        model.eval()

        pred_matrix = np.empty((n_scenarios, n_test), dtype=np.float32)
        for s_idx, s_data in enumerate(scenario_cache):
            sc = s_data["scenario"]
            x_tensor = s_data["inputs_by_version"][ver]
            loader = DataLoader(
                TensorDataset(x_tensor, y_norm_tensor),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=pin_mem,
            )
            t0 = time.perf_counter()
            out = predict_pytorch_model(
                model=model, dataloader=loader, device=device, scaler=scaler
            )
            eval_ms = (time.perf_counter() - t0) * 1000.0

            y_pred = out["y_pred_raw"]
            if not np.allclose(out["y_true_raw"], y_true_raw, atol=1e-2, rtol=0.0):
                raise AssertionError(f"Test target alignment mismatch on {rid} / {sc.scenario_id}.")
            m = compute_regression_metrics(y_true_raw, y_pred)
            pred_matrix[s_idx] = y_pred.astype(np.float32)

            metric_rows.append(
                {
                    "run_id": rid,
                    "model_kind": "neural",
                    "architecture": arch,
                    "version": ver,
                    "seed": seed,
                    "scenario_id": sc.scenario_id,
                    "pattern": sc.pattern,
                    "missing_count": int(sc.missing_count),
                    "is_held_out": bool(sc.is_held_out),
                    "eval_device": str(device),
                    "best_epoch": int(entry["best_epoch"]),
                    "best_val_mixed_mae": float(entry["best_val_mixed_mae"]),
                    "eval_runtime_ms": float(eval_ms),
                    "mask_sha256": s_data["mask_sha256"],
                    **m,
                }
            )

        pred_path = save_run_predictions(
            predictions_dir=predictions_dir,
            run_id=rid,
            scenario_ids=scenario_ids,
            y_pred_raw_matrix=pred_matrix,
        )
        prediction_manifest_runs.append(
            {
                "run_id": rid,
                "model_kind": "neural",
                "architecture": arch,
                "version": ver,
                "seed": seed,
                "path": to_project_relative(pred_path),
                "sha256": compute_sha256(pred_path),
                "shape": [int(pred_matrix.shape[0]), int(pred_matrix.shape[1])],
                "size_bytes": int(pred_path.stat().st_size),
            }
        )

        del model, ckpt_payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Evaluate non-parametric baselines (Persistence + Seasonal Average).
    logger.info(
        "Evaluating Persistence and Seasonal Average baselines across %d scenarios...", n_scenarios
    )
    pers = PersistenceBaseline()
    pers_matrix = np.empty((n_scenarios, n_test), dtype=np.float32)
    for s_idx, s_data in enumerate(scenario_cache):
        sc = s_data["scenario"]
        t0 = time.perf_counter()
        pred = pers.predict(
            corrupted_traffic_matrix=s_data["corrupted_traffic_raw"],
            observation_masks=s_data["masks"],
            target_timestamps=test_base.target_timestamps,
            fallback_lookup=fallback,
        )
        eval_ms = (time.perf_counter() - t0) * 1000.0
        pers_matrix[s_idx] = pred.astype(np.float32)
        m = compute_regression_metrics(y_true_raw, pred)
        metric_rows.append(
            {
                "run_id": "baseline_persistence",
                "model_kind": "baseline",
                "architecture": "persistence",
                "version": "V1_mask_aware",
                "seed": -1,
                "scenario_id": sc.scenario_id,
                "pattern": sc.pattern,
                "missing_count": int(sc.missing_count),
                "is_held_out": bool(sc.is_held_out),
                "eval_device": "cpu",
                "best_epoch": 0,
                "best_val_mixed_mae": np.nan,
                "eval_runtime_ms": float(eval_ms),
                "mask_sha256": s_data["mask_sha256"],
                **m,
            }
        )
    pers_path = save_run_predictions(
        predictions_dir, "baseline_persistence", scenario_ids, pers_matrix
    )
    prediction_manifest_runs.append(
        {
            "run_id": "baseline_persistence",
            "model_kind": "baseline",
            "architecture": "persistence",
            "version": "V1_mask_aware",
            "seed": None,
            "path": to_project_relative(pers_path),
            "sha256": compute_sha256(pers_path),
            "shape": [int(pers_matrix.shape[0]), int(pers_matrix.shape[1])],
            "size_bytes": int(pers_path.stat().st_size),
        }
    )

    seas = SeasonalAverageBaseline(fallback)
    seas_matrix = np.empty((n_scenarios, n_test), dtype=np.float32)
    t0 = time.perf_counter()
    seas_pred_once = seas.predict(test_base.target_timestamps)
    seas_ms = (time.perf_counter() - t0) * 1000.0
    seas_metrics_once = compute_regression_metrics(y_true_raw, seas_pred_once)
    for s_idx, s_data in enumerate(scenario_cache):
        sc = s_data["scenario"]
        seas_matrix[s_idx] = seas_pred_once.astype(np.float32)
        metric_rows.append(
            {
                "run_id": "baseline_seasonal_average",
                "model_kind": "baseline",
                "architecture": "seasonal_average",
                "version": "training_profiles",
                "seed": -1,
                "scenario_id": sc.scenario_id,
                "pattern": sc.pattern,
                "missing_count": int(sc.missing_count),
                "is_held_out": bool(sc.is_held_out),
                "eval_device": "cpu",
                "best_epoch": 0,
                "best_val_mixed_mae": np.nan,
                "eval_runtime_ms": float(seas_ms),
                "mask_sha256": s_data["mask_sha256"],
                **seas_metrics_once,
            }
        )
    seas_path = save_run_predictions(
        predictions_dir, "baseline_seasonal_average", scenario_ids, seas_matrix
    )
    prediction_manifest_runs.append(
        {
            "run_id": "baseline_seasonal_average",
            "model_kind": "baseline",
            "architecture": "seasonal_average",
            "version": "training_profiles",
            "seed": None,
            "path": to_project_relative(seas_path),
            "sha256": compute_sha256(seas_path),
            "shape": [int(seas_matrix.shape[0]), int(seas_matrix.shape[1])],
            "size_bytes": int(seas_path.stat().st_size),
        }
    )

    # 3. Evaluate all 6 XGBoost baselines.
    for x_idx, entry in enumerate(verified_xgb, start=1):
        rid = str(entry["run_id"])
        b_name = str(entry["baseline"])
        ver = str(entry["variant"])
        seed = int(entry["seed"])
        logger.info("[%d/6] Evaluating XGBoost baseline %s (%s seed=%d)", x_idx, rid, ver, seed)
        xgb_model = XGBoostTrafficBaseline.load(entry["model_dir"])
        xgb_matrix = np.empty((n_scenarios, n_test), dtype=np.float32)
        for s_idx, s_data in enumerate(scenario_cache):
            sc = s_data["scenario"]
            x_np = s_data["inputs_by_version"][ver].numpy()
            t0 = time.perf_counter()
            pred = xgb_model.predict_raw(x_np, scaler)
            eval_ms = (time.perf_counter() - t0) * 1000.0
            xgb_matrix[s_idx] = pred.astype(np.float32)
            m = compute_regression_metrics(y_true_raw, pred)
            metric_rows.append(
                {
                    "run_id": rid,
                    "model_kind": "baseline",
                    "architecture": b_name,
                    "version": ver,
                    "seed": seed,
                    "scenario_id": sc.scenario_id,
                    "pattern": sc.pattern,
                    "missing_count": int(sc.missing_count),
                    "is_held_out": bool(sc.is_held_out),
                    "eval_device": "cpu",
                    "best_epoch": int(xgb_model.hyperparameters["n_estimators"]),
                    "best_val_mixed_mae": np.nan,
                    "eval_runtime_ms": float(eval_ms),
                    "mask_sha256": s_data["mask_sha256"],
                    **m,
                }
            )
        x_path = save_run_predictions(predictions_dir, rid, scenario_ids, xgb_matrix)
        prediction_manifest_runs.append(
            {
                "run_id": rid,
                "model_kind": "baseline",
                "architecture": b_name,
                "version": ver,
                "seed": seed,
                "path": to_project_relative(x_path),
                "sha256": compute_sha256(x_path),
                "shape": [int(xgb_matrix.shape[0]), int(xgb_matrix.shape[1])],
                "size_bytes": int(x_path.stat().st_size),
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    if len(metrics_df) != 924:
        raise AssertionError(f"Expected 924 evaluation rows; got {len(metrics_df)}.")
    if metrics_df.duplicated(subset=["run_id", "scenario_id"]).any():
        raise AssertionError("Duplicate (run_id, scenario_id) evaluation rows detected.")

    per_run_csv = metrics_dir / "test_metrics_per_run.csv"
    metrics_df.to_csv(per_run_csv, index=False)

    pred_manifest_path = write_prediction_manifest(
        predictions_dir=predictions_dir,
        metrics_dir=metrics_dir,
        shared_context_path=shared_ctx_path,
        run_entries=prediction_manifest_runs,
        scenario_ids=scenario_ids,
        test_sample_count=n_test,
    )

    return {
        "total_evaluations": int(len(metrics_df)),
        "neural_evaluations": int((metrics_df["model_kind"] == "neural").sum()),
        "baseline_evaluations": int((metrics_df["model_kind"] == "baseline").sum()),
        "per_run_csv": str(per_run_csv),
        "prediction_manifest": str(pred_manifest_path),
    }
