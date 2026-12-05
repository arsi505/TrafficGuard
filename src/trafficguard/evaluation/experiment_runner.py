"""Production experiment protocol lock, sequential execution grid, and validation ranking."""

from __future__ import annotations

import gc
import json
import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from trafficguard.data.download import compute_sha256
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.evaluation.baselines import (
    HistoricalFallbackLookup,
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
)
from trafficguard.evaluation.metrics import compute_regression_metrics
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset
from trafficguard.robustness.scenarios import SCENARIO_REGISTRY
from trafficguard.training.device import resolve_device
from trafficguard.training.experiment import (
    generate_experiment_registry,
    resolve_checkpoint_dir,
    to_project_relative,
)
from trafficguard.training.trainer import train_single_experiment
from trafficguard.training.validation import SharedValidationProtocol
from trafficguard.utils.config import get_project_root, load_config, resolve_project_path

logger = logging.getLogger(__name__)


def _current_git_head() -> str:
    """Return current Git commit hash or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=get_project_root(),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def verify_pre_d7_integrity(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Verify D1-D6 scientific fingerprints, manifests, and registry counts before D7 execution."""
    cfg = load_config(config_path)
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    raw_manifest = json.loads((raw_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    raw_csv_path = raw_dir / cfg["dataset"]["expected_filename"]
    observed_raw_sha = compute_sha256(raw_csv_path)
    expected_raw_sha = raw_manifest["files"]["dataset"]["sha256"]
    if observed_raw_sha != expected_raw_sha:
        raise ValueError(
            f"Raw dataset SHA-256 mismatch: expected {expected_raw_sha}, got {observed_raw_sha}."
        )

    prep_manifest = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    prep_fp = prep_manifest["scientific_fingerprint_sha256"]

    scenario_manifest = json.loads(
        (metrics_dir / "scenario_manifest.json").read_text(encoding="utf-8")
    )
    if len(SCENARIO_REGISTRY) != 21 or len(scenario_manifest.get("scenarios", [])) != 21:
        raise ValueError("Scenario manifest integrity check failed: expected 21 scenarios.")

    val_manifest = json.loads(
        (metrics_dir / "validation_protocol_manifest.json").read_text(encoding="utf-8")
    )
    val_fp = val_manifest["protocol_fingerprint"]

    registry = generate_experiment_registry(config_path=config_path)
    counts = registry["counts"]
    expected_counts = {
        "neural_runs": 36,
        "baseline_definitions": 8,
        "primary_scenarios": 17,
        "held_out_scenarios": 4,
        "total_scenarios": 21,
        "neural_primary_evaluations": 612,
        "neural_held_out_evaluations": 144,
        "neural_total_evaluations": 756,
        "baseline_total_evaluations": 168,
    }
    for k, v in expected_counts.items():
        if int(counts[k]) != v:
            raise ValueError(f"Registry count mismatch for {k}: expected {v}, got {counts[k]}.")

    test_count = int(prep_manifest["arrays"]["test"]["X_shape"][0])
    if test_count != 7662:
        raise ValueError(f"Expected 7662 test samples; got {test_count}.")

    return {
        "verified": True,
        "raw_dataset_sha256": observed_raw_sha,
        "preprocessing_fingerprint": prep_fp,
        "validation_protocol_fingerprint": val_fp,
        "test_sample_count": test_count,
        "counts": counts,
    }


def freeze_experiment_protocol_lock(
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze immutable D7 experiment protocol prior to final test evaluation."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    lock_path = (
        resolve_project_path(output_path)
        if output_path is not None
        else (metrics_dir / "experiment_protocol_lock.json")
    )

    pre = verify_pre_d7_integrity(config_path=config_path)
    registry = generate_experiment_registry(config_path=config_path)

    payload: dict[str, Any] = {
        "phase": "D7",
        "protocol_frozen_utc": datetime.now(UTC).isoformat(),
        "git_commit": _current_git_head(),
        "config_path": str(config_path).replace("\\", "/"),
        "raw_dataset_sha256": pre["raw_dataset_sha256"],
        "preprocessing_fingerprint": pre["preprocessing_fingerprint"],
        "validation_protocol_fingerprint": pre["validation_protocol_fingerprint"],
        "model_selection_criterion": {
            "metric": "validation_mixed_mae",
            "mode": "min",
            "source": "SharedValidationProtocol (validation.npz, eval_seed=202606)",
            "early_stopping_patience": int(cfg["training"]["early_stopping_patience"]),
            "min_delta": float(cfg["training"]["early_stopping_min_delta"]),
            "selection_rule": (
                "Each run selects best_model.pt minimizing validation_mixed_mae; "
                "best model family/version is recorded prior to test.npz evaluation."
            ),
        },
        "expected_counts": {
            **pre["counts"],
            "total_evaluations": int(pre["counts"]["neural_total_evaluations"])
            + int(pre["counts"]["baseline_total_evaluations"]),
            "test_sample_count": int(pre["test_sample_count"]),
            "logical_predictions_total": (
                int(pre["counts"]["neural_total_evaluations"])
                + int(pre["counts"]["baseline_total_evaluations"])
            )
            * int(pre["test_sample_count"]),
        },
        "training_hyperparameters": dict(cfg["training"]),
        "models_config": dict(cfg["models"]),
        "baselines_config": dict(cfg["baselines"]),
        "robustness_config": dict(cfg["robustness"]),
        "research_questions": {
            "RQ1": "Effect of reliability-aware architecture design (1D-CNN vs LSTM vs CNN-LSTM) on clean and outage robustness.",
            "RQ2": "Incremental contribution of mixed-outage training (V2), observation mask (V3), and staleness features (V4) over V1.",
            "RQ3": "Impact of outage position (early, middle, recent, random) and severity (k in {3,6,9,12}) on MAE/RMSE.",
            "RQ4": "Generalization to unseen two-burst temporal outage patterns never included in training or validation.",
            "RQ5": "Accuracy-efficiency trade-offs against persistence, seasonal average, and standard/robust XGBoost baselines.",
        },
        "statistical_reporting_policy": {
            "seed_aggregation": "Mean, sample SD (ddof=1), median, min, max across seeds [42, 123, 2026].",
            "consistency_metric": "Seed-matched pairwise win count (out of 3 paired seeds).",
            "autocorrelation_safeguard": (
                "Overlapping sliding windows in test.npz (stride=1) are serially correlated; "
                "do NOT compute naive independent-sample p-values over N=7662 windows."
            ),
        },
        "run_identities": {
            "neural": [
                {
                    "run_id": r["run_id"],
                    "config_fingerprint": r["config_fingerprint"],
                    "architecture": r["architecture"],
                    "version": r["version"],
                    "seed": r["seed"],
                }
                for r in registry["neural_runs"]
            ],
            "baselines": registry["baseline_runs"],
        },
    }

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Froze experiment protocol lock at %s", lock_path)
    return payload


def _verify_protocol_lock_matches(
    lock_path: Path, config_path: str | Path = "configs/default.yaml"
) -> dict[str, Any]:
    """Ensure frozen protocol lock matches current fingerprints and config."""
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Frozen protocol lock missing: {lock_path}. Freeze protocol before experiments."
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pre = verify_pre_d7_integrity(config_path=config_path)
    for key in (
        "raw_dataset_sha256",
        "preprocessing_fingerprint",
        "validation_protocol_fingerprint",
    ):
        if lock.get(key) != pre[key]:
            raise ValueError(
                f"Protocol lock mismatch on {key}: lock={lock.get(key)}, current={pre[key]}."
            )
    return lock


def _run_production_baseline_entry(
    entry: dict[str, Any],
    cfg: dict[str, Any],
    val_proto: SharedValidationProtocol,
    scaler: TrafficVolumeScaler,
    fallback: HistoricalFallbackLookup,
    config_path: str | Path,
    resume: bool,
    restart: bool,
) -> dict[str, Any]:
    """Execute or verify/resume one production baseline definition."""
    b_name = entry["baseline"]
    seed = entry["seed"]
    ckpt_base = resolve_project_path(cfg["paths"]["checkpoints"]) / "production" / "baselines"
    y_val_raw = val_proto.y_raw.reshape(-1)
    started_utc = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()

    if b_name == "persistence":
        pers = PersistenceBaseline()
        corr_val = val_proto.val_base.traffic_raw.copy()
        corr_val[val_proto.mixed_masks == 0] = float("nan")
        pred_m = pers.predict(
            corrupted_traffic_matrix=corr_val,
            observation_masks=val_proto.mixed_masks,
            target_timestamps=val_proto.target_timestamps,
            fallback_lookup=fallback,
        )
        pred_c = pers.predict(
            corrupted_traffic_matrix=val_proto.val_base.traffic_raw,
            observation_masks=val_proto.clean_masks,
        )
        m_mixed = compute_regression_metrics(y_val_raw, pred_m)
        m_clean = compute_regression_metrics(y_val_raw, pred_c)
        runtime_sec = time.perf_counter() - t0
        return {
            "run_id": entry["run_id"],
            "model_kind": "baseline",
            "architecture": "persistence",
            "version": entry["variant"],
            "seed": None,
            "status": "completed",
            "device": "cpu",
            "epochs_completed": 0,
            "best_epoch": 0,
            "best_val_mixed_mae": float(m_mixed["mae"]),
            "best_val_clean_mae": float(m_clean["mae"]),
            "early_stopped": False,
            "stopping_reason": "non_parametric",
            "runtime_sec": float(runtime_sec),
            "max_cuda_allocated_mb": None,
            "checkpoint_path": "",
            "started_at_utc": started_utc,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "config_fingerprint": f"baseline_{b_name}",
        }

    if b_name == "seasonal_average":
        seas = SeasonalAverageBaseline(fallback)
        pred_s = seas.predict(val_proto.target_timestamps)
        m_mixed = compute_regression_metrics(y_val_raw, pred_s)
        runtime_sec = time.perf_counter() - t0
        return {
            "run_id": entry["run_id"],
            "model_kind": "baseline",
            "architecture": "seasonal_average",
            "version": entry["variant"],
            "seed": None,
            "status": "completed",
            "device": "cpu",
            "epochs_completed": 0,
            "best_epoch": 0,
            "best_val_mixed_mae": float(m_mixed["mae"]),
            "best_val_clean_mae": float(m_mixed["mae"]),
            "early_stopped": False,
            "stopping_reason": "non_parametric",
            "runtime_sec": float(runtime_sec),
            "max_cuda_allocated_mb": None,
            "checkpoint_path": "",
            "started_at_utc": started_utc,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "config_fingerprint": f"baseline_{b_name}",
        }

    if b_name in {"xgboost_standard", "xgboost_robust"}:
        variant = str(entry["variant"])
        assert seed is not None
        save_dir = ckpt_base / b_name / f"seed_{int(seed)}"
        model_path = save_dir / "xgb_model.json"
        meta_path = save_dir / "xgb_metadata.json"

        resumed_ok = False
        fit_runtime = 0.0
        if resume and not restart and model_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_trees = int(cfg["baselines"]["xgboost"]["n_estimators"])
            if (
                meta.get("preprocessing_fingerprint") == val_proto.preprocessing_fingerprint
                and int(meta.get("hyperparameters", {}).get("n_estimators", -1)) == expected_trees
                and int(meta.get("seed", -1)) == int(seed)
            ):
                xgb_model = XGBoostTrafficBaseline.load(save_dir)
                fit_runtime = float(meta.get("fit_runtime_sec", 0.0))
                resumed_ok = True

        if not resumed_ok:
            train_ds = TrafficGuardRobustDataset.from_config(
                split="train",
                version=variant,
                mode="train",
                config_path=config_path,
                experiment_seed=int(seed),
                epoch=0,
            )
            xgb_model = XGBoostTrafficBaseline(variant=variant, seed=int(seed))
            fit_t0 = time.perf_counter()
            fit_info = xgb_model.fit_from_robust_dataset(train_ds)
            fit_runtime = time.perf_counter() - fit_t0
            xgb_model.save(
                save_dir,
                extra_metadata={
                    "preprocessing_fingerprint": val_proto.preprocessing_fingerprint,
                    "validation_protocol_fingerprint": val_proto.protocol_fingerprint,
                    "fit_runtime_sec": float(fit_runtime),
                    **fit_info,
                },
            )
            xgb_model = XGBoostTrafficBaseline.load(save_dir)

        x_val_m = (
            val_proto.mixed_v4_tensor[:, :, :7].numpy()
            if variant == "V1"
            else val_proto.mixed_v4_tensor.numpy()
        )
        x_val_c = (
            val_proto.clean_v4_tensor[:, :, :7].numpy()
            if variant == "V1"
            else val_proto.clean_v4_tensor.numpy()
        )
        m_mixed = compute_regression_metrics(y_val_raw, xgb_model.predict_raw(x_val_m, scaler))
        m_clean = compute_regression_metrics(y_val_raw, xgb_model.predict_raw(x_val_c, scaler))
        total_runtime = fit_runtime if resumed_ok else (time.perf_counter() - t0)
        return {
            "run_id": entry["run_id"],
            "model_kind": "baseline",
            "architecture": b_name,
            "version": variant,
            "seed": int(seed),
            "status": "completed",
            "device": str(xgb_model.hyperparameters.get("device", "cpu")),
            "epochs_completed": int(xgb_model.hyperparameters["n_estimators"]),
            "best_epoch": int(xgb_model.hyperparameters["n_estimators"]),
            "best_val_mixed_mae": float(m_mixed["mae"]),
            "best_val_clean_mae": float(m_clean["mae"]),
            "early_stopped": False,
            "stopping_reason": "n_estimators_complete",
            "runtime_sec": float(total_runtime),
            "max_cuda_allocated_mb": None,
            "checkpoint_path": to_project_relative(model_path),
            "started_at_utc": started_utc,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "config_fingerprint": f"baseline_{b_name}_{variant.lower()}_seed{int(seed)}",
        }

    raise ValueError(f"Unknown baseline entry {b_name!r}.")


def record_validation_model_selection(
    summary_df: pd.DataFrame,
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Identify and persist validation-selected best run/family BEFORE touching test data."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    out_path = (
        resolve_project_path(output_path)
        if output_path is not None
        else (metrics_dir / "validation_model_selection.json")
    )

    neural_df = summary_df[summary_df["model_kind"] == "neural"].copy()
    if len(neural_df) != 36:
        raise ValueError(
            f"Expected 36 completed neural runs before validation selection; got {len(neural_df)}."
        )
    if (neural_df["status"] != "completed").any():
        raise ValueError("All 36 neural runs must have status=='completed' before selection.")

    grouped = (
        neural_df.groupby(["architecture", "version"], as_index=False)
        .agg(
            val_mixed_mae_mean=("best_val_mixed_mae", "mean"),
            val_mixed_mae_std=("best_val_mixed_mae", "std"),
            val_clean_mae_mean=("best_val_clean_mae", "mean"),
            val_clean_mae_std=("best_val_clean_mae", "std"),
            mean_epochs=("epochs_completed", "mean"),
            total_runtime_sec=("runtime_sec", "sum"),
        )
        .sort_values("val_mixed_mae_mean", ascending=True)
        .reset_index(drop=True)
    )
    best_family = grouped.iloc[0].to_dict()
    best_single_run = neural_df.sort_values("best_val_mixed_mae", ascending=True).iloc[0].to_dict()

    payload = {
        "recorded_utc": datetime.now(UTC).isoformat(),
        "selection_criterion": "min validation_mixed_mae (computed prior to test evaluation)",
        "selected_family": {
            "architecture": str(best_family["architecture"]),
            "version": str(best_family["version"]),
            "val_mixed_mae_mean": float(best_family["val_mixed_mae_mean"]),
            "val_mixed_mae_std": float(best_family["val_mixed_mae_std"]),
            "val_clean_mae_mean": float(best_family["val_clean_mae_mean"]),
        },
        "selected_single_run": {
            "run_id": str(best_single_run["run_id"]),
            "architecture": str(best_single_run["architecture"]),
            "version": str(best_single_run["version"]),
            "seed": int(best_single_run["seed"]),
            "best_epoch": int(best_single_run["best_epoch"]),
            "best_val_mixed_mae": float(best_single_run["best_val_mixed_mae"]),
            "best_val_clean_mae": float(best_single_run["best_val_clean_mae"]),
        },
        "neural_family_validation_ranking": grouped.to_dict(orient="records"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "Recorded validation-selected model before test eval: %s", payload["selected_family"]
    )
    return payload


def run_production_training_grid(
    config_path: str | Path = "configs/default.yaml",
    resume: bool = True,
    restart: bool = False,
    device_override: str | None = None,
    filter_run_ids: list[str] | None = None,
    neural_only: bool = False,
    baselines_only: bool = False,
) -> dict[str, Any]:
    """Sequentially train all 36 neural runs and 8 production baselines."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    lock_path = metrics_dir / "experiment_protocol_lock.json"
    if not lock_path.is_file():
        freeze_experiment_protocol_lock(config_path=config_path, output_path=lock_path)
    else:
        _verify_protocol_lock_matches(lock_path=lock_path, config_path=config_path)

    registry = generate_experiment_registry(config_path=config_path)
    device_spec = device_override or str(cfg["training"].get("device", "auto"))
    resolved_dev = resolve_device(device_spec)
    logger.info("Production runner resolved PyTorch device: %s", resolved_dev)

    overrides = {"training": {"device": str(resolved_dev)}} if device_override else None
    filter_set = set(filter_run_ids) if filter_run_ids else None

    execution_records: list[dict[str, Any]] = []
    manifest_path = metrics_dir / "experiment_execution_manifest.json"
    summary_csv_path = metrics_dir / "production_training_summary.csv"

    # Keep prior records for runs not in filter_set when running subsets cleanly.
    prior_by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file() and resume and not restart:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rec in prev.get("runs", []):
            prior_by_id[str(rec["run_id"])] = rec

    if not baselines_only:
        total_neural = len(registry["neural_runs"])
        for idx, entry in enumerate(registry["neural_runs"], start=1):
            rid = str(entry["run_id"])
            if filter_set is not None and rid not in filter_set:
                if rid in prior_by_id:
                    execution_records.append(prior_by_id[rid])
                continue

            arch = str(entry["architecture"])
            ver = str(entry["version"])
            seed = int(entry["seed"])
            logger.info(
                "[%d/%d] Training neural run %s (%s %s seed=%d)",
                idx,
                total_neural,
                rid,
                arch,
                ver,
                seed,
            )

            ckpt_dir = resolve_checkpoint_dir(arch, ver, seed, mode="production")
            run_resume = bool(
                resume and not restart and (ckpt_dir / "latest_checkpoint.pt").is_file()
            )
            out = train_single_experiment(
                architecture=arch,
                version=ver,
                seed=seed,
                mode="production",
                config_path=config_path,
                config_overrides=overrides,
                train_split="train",
                val_split="validation",
                resume=run_resume,
                restart=restart,
            )
            man = out["manifest"]
            rec = {
                "run_id": man.run_id,
                "model_kind": "neural",
                "architecture": man.architecture,
                "version": man.version,
                "seed": int(man.seed),
                "status": man.status,
                "device": man.device_resolved,
                "epochs_completed": int(man.completed_epochs),
                "best_epoch": int(man.best_epoch) if man.best_epoch is not None else None,
                "best_val_mixed_mae": float(man.best_val_mixed_mae)
                if man.best_val_mixed_mae is not None
                else None,
                "best_val_clean_mae": float(man.best_val_clean_mae)
                if man.best_val_clean_mae is not None
                else None,
                "early_stopped": bool(man.early_stopped),
                "stopping_reason": man.stopping_reason,
                "runtime_sec": float(man.total_runtime_sec),
                "max_cuda_allocated_mb": man.max_cuda_allocated_mb,
                "checkpoint_path": man.best_checkpoint_path,
                "started_at_utc": man.started_at_utc,
                "ended_at_utc": man.ended_at_utc,
                "config_fingerprint": man.config_fingerprint,
            }
            execution_records.append(rec)

            # Release GPU memory strictly between sequential runs.
            del out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not neural_only:
        processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
        scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
        fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
        val_proto = SharedValidationProtocol.from_config(config_path=config_path)

        total_base = len(registry["baseline_runs"])
        for b_idx, entry in enumerate(registry["baseline_runs"], start=1):
            rid = str(entry["run_id"])
            if filter_set is not None and rid not in filter_set:
                if rid in prior_by_id:
                    execution_records.append(prior_by_id[rid])
                continue
            logger.info("[%d/%d] Running production baseline %s", b_idx, total_base, rid)
            rec = _run_production_baseline_entry(
                entry=entry,
                cfg=cfg,
                val_proto=val_proto,
                scaler=scaler,
                fallback=fallback,
                config_path=config_path,
                resume=resume,
                restart=restart,
            )
            execution_records.append(rec)

    def _record_key(rec: dict[str, Any]) -> tuple[str, str, str, int]:
        raw_seed = rec.get("seed")
        seed_val = int(raw_seed) if raw_seed is not None and not pd.isna(raw_seed) else -1
        return (
            str(rec.get("model_kind", "")),
            str(rec.get("architecture", "")),
            str(rec.get("version", "")),
            seed_val,
        )

    # Preserve canonical registry order using (model_kind, architecture, version, seed).
    rec_by_key = {_record_key(r): r for r in execution_records}
    prior_by_key = {_record_key(r): r for r in prior_by_id.values()}
    ordered_records: list[dict[str, Any]] = []
    for entry in registry["neural_runs"]:
        k = ("neural", str(entry["architecture"]), str(entry["version"]), int(entry["seed"]))
        if k in rec_by_key:
            ordered_records.append(rec_by_key[k])
        elif k in prior_by_key:
            ordered_records.append(prior_by_key[k])
    for entry in registry["baseline_runs"]:
        raw_s = entry.get("seed")
        s_val = int(raw_s) if raw_s is not None else -1
        k = ("baseline", str(entry["baseline"]), str(entry["variant"]), s_val)
        if k in rec_by_key:
            ordered_records.append(rec_by_key[k])
        elif k in prior_by_key:
            ordered_records.append(prior_by_key[k])

    summary_df = pd.DataFrame(ordered_records)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv_path, index=False)

    neural_completed = int(
        summary_df[
            (summary_df["model_kind"] == "neural") & (summary_df["status"] == "completed")
        ].shape[0]
    )
    baseline_completed = int(
        summary_df[
            (summary_df["model_kind"] == "baseline") & (summary_df["status"] == "completed")
        ].shape[0]
    )

    selection_payload: dict[str, Any] | None = None
    if neural_completed == 36:
        selection_payload = record_validation_model_selection(
            summary_df=summary_df, config_path=config_path
        )

    exec_manifest = {
        "phase": "D7",
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "preprocessing_fingerprint": registry["preprocessing_fingerprint"],
        "validation_protocol_fingerprint": registry["validation_protocol_fingerprint"],
        "counts": {
            "neural_completed": neural_completed,
            "neural_expected": 36,
            "baseline_completed": baseline_completed,
            "baseline_expected": 8,
            "total_records": len(ordered_records),
        },
        "validation_model_selection_recorded": selection_payload is not None,
        "runs": ordered_records,
    }
    manifest_path.write_text(json.dumps(exec_manifest, indent=2), encoding="utf-8")

    # Sync production run statuses back into experiment_registry.json when complete.
    ordered_by_key = {_record_key(r): r for r in ordered_records}
    for n_entry in registry["neural_runs"]:
        k = ("neural", str(n_entry["architecture"]), str(n_entry["version"]), int(n_entry["seed"]))
        if k in ordered_by_key:
            matched = ordered_by_key[k]
            n_entry["status"] = str(matched["status"])
            n_entry["executed_run_id"] = str(matched["run_id"])
            n_entry["executed_config_fingerprint"] = str(matched["config_fingerprint"])
    registry["phase"] = "D7_production_execution"
    (metrics_dir / "experiment_registry.json").write_text(
        json.dumps(registry, indent=2), encoding="utf-8"
    )

    return {
        "manifest_path": str(manifest_path),
        "summary_csv_path": str(summary_csv_path),
        "neural_completed": neural_completed,
        "baseline_completed": baseline_completed,
        "validation_selection": selection_payload,
    }
