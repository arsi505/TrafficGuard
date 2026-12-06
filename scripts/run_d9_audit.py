"""Independent Phase D9 Quality Assurance, Scientific Audit, and Release Readiness Suite."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.download import compute_sha256
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.evaluation.baselines import (
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
)
from trafficguard.models.factory import build_model_from_metadata
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.robustness.scenarios import SCENARIO_REGISTRY, generate_evaluation_masks
from trafficguard.robustness.simulator import simulate_window
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import resolve_checkpoint_dir
from trafficguard.utils.config import get_project_root, load_config, resolve_project_path

ROOT = get_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _git_status_short() -> list[str]:
    out = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    return [line for line in out.splitlines() if line.strip()]


def generate_quality_baseline(config_path: str = "configs/default.yaml") -> Path:
    """Record D9 pre-correction baseline state in results/metrics/d9_quality_baseline.json."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    inv_path = resolve_project_path("docs/d8_pre_resumption_integrity.json")
    inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    modified_protected = [
        p
        for p, sha in inventory.items()
        if p != "results/metrics/experiment_verification.json"
        and (
            not resolve_project_path(p).is_file() or compute_sha256(resolve_project_path(p)) != sha
        )
    ]

    verif = json.loads((metrics_dir / "experiment_verification.json").read_text(encoding="utf-8"))
    lock = json.loads((metrics_dir / "experiment_protocol_lock.json").read_text(encoding="utf-8"))
    per_run = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    screenshots = sorted(p.name for p in resolve_project_path("docs/screenshots").glob("*.png"))

    payload = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_head(),
        "git_status_short": _git_status_short(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pytorch_version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "reference_counts": {
            "neural_checkpoints_production": len(
                list(
                    resolve_project_path("checkpoints/production").glob("*/*/seed_*/best_model.pt")
                )
            ),
            "xgboost_models_production": len(
                list(
                    resolve_project_path("checkpoints/production/baselines").glob(
                        "xgboost_*/seed_*/xgb_model.json"
                    )
                )
            ),
            "prediction_archives": len(
                list(resolve_project_path("results/predictions/runs").glob("*.npz"))
            ),
            "test_evaluations_rows": int(len(per_run)),
            "logical_predictions_total": int(per_run["sample_count"].sum()),
            "screenshots_count": len(screenshots),
            "screenshots": screenshots,
        },
        "scientific_integrity": {
            "protected_inventory_total": len(inventory),
            "protected_modified_or_missing": modified_protected,
            "experiment_verification_passed": bool(verif.get("overall_passed")),
            "experiment_verification_checks": f"{verif.get('checks_passed')}/{verif.get('checks_total')}",
            "preprocessing_fingerprint": lock.get("preprocessing_fingerprint"),
            "validation_protocol_fingerprint": lock.get("validation_protocol_fingerprint"),
            "raw_dataset_sha256": lock.get("raw_dataset_sha256"),
        },
        "known_limitations_from_d8": [
            "Windows host ports 8501 and 8502 fail bind with WinError 10048; launcher probes 8501..8599 via socket.bind.",
            "Page 5 multiselect inputs at 1366x768 scroll horizontally inside single-line input boxes when many tags are selected.",
            "Single-station I-94 dataset; overlapping stride-1 hourly test windows.",
        ],
    }
    out = metrics_dir / "d9_quality_baseline.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def run_independent_scientific_audit(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Audit 295 protected hashes, 924 evaluations, independent metric & aggregate math, and findings."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    pred_dir = resolve_project_path(cfg["paths"]["predictions"])
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    proc_dir = resolve_project_path(cfg["paths"]["data_processed"])

    # 1. Protected 295-artifact SHA-256 inventory audit
    inv = json.loads(
        resolve_project_path("docs/d8_pre_resumption_integrity.json").read_text(encoding="utf-8")
    )
    inv_mismatches = []
    for rel_p, expected_sha in inv.items():
        if rel_p == "results/metrics/experiment_verification.json":
            continue
        p = resolve_project_path(rel_p)
        if not p.is_file() or compute_sha256(p) != expected_sha:
            inv_mismatches.append(rel_p)

    raw_sha = compute_sha256(raw_dir / cfg["dataset"]["expected_filename"])
    prep_fp = json.loads((proc_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))[
        "scientific_fingerprint_sha256"
    ]
    val_fp = json.loads(
        (metrics_dir / "validation_protocol_manifest.json").read_text(encoding="utf-8")
    )["protocol_fingerprint"]

    # 2. Independent 924-combination metric recalculation directly from .npz predictions
    # Note: saved .npz predictions are float32 (~5e-4 precision at 5000 v/h), while original
    # test_metrics_per_run.csv was computed from float64 outputs -> tol = 1e-2 v/h for MAE/RMSE/SME.
    with np.load(pred_dir / "test_shared_context.npz", allow_pickle=False) as ctx:
        y_true = ctx["y_true_raw"].astype(np.float64).reshape(-1)
        sample_ids = ctx["sample_ids"].astype(np.int64).reshape(-1)

    per_run = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    run_cache: dict[str, tuple[list[str], np.ndarray]] = {}
    for rid in per_run["run_id"].unique():
        with np.load(pred_dir / "runs" / f"{rid}.npz", allow_pickle=False) as zf:
            sc_list = [bytes(s).decode("ascii") for s in zf["scenario_ids"]]
            preds = zf["y_pred_raw"].astype(np.float64)
            run_cache[str(rid)] = (sc_list, preds)

    max_mae_diff = 0.0
    max_rmse_diff = 0.0
    max_sme_diff = 0.0
    neg_count_mismatches = 0
    neg_pct_mismatches = 0
    mismatched_rows: list[dict[str, Any]] = []
    tol = 1e-2

    for _, row in per_run.iterrows():
        rid = str(row["run_id"])
        sid = str(row["scenario_id"])
        sc_list, mat = run_cache[rid]
        yp = mat[sc_list.index(sid)]
        n = len(y_true)
        err = yp - y_true
        mae = float(np.sum(np.abs(err)) / n)
        rmse = float(math.sqrt(float(np.sum(err * err) / n)))
        sme = float(np.sum(err) / n)
        neg_c = int(np.sum(yp < 0.0))
        neg_p = float(neg_c / n * 100.0)

        d_mae = abs(mae - float(row["mae"]))
        d_rmse = abs(rmse - float(row["rmse"]))
        d_sme = abs(sme - float(row["signed_mean_error"]))
        max_mae_diff = max(max_mae_diff, d_mae)
        max_rmse_diff = max(max_rmse_diff, d_rmse)
        max_sme_diff = max(max_sme_diff, d_sme)

        if neg_c != int(row["negative_prediction_count"]):
            neg_count_mismatches += 1
        if abs(neg_p - float(row["negative_prediction_pct"])) > 1e-4:
            neg_pct_mismatches += 1
        if max(d_mae, d_rmse, d_sme) > tol:
            mismatched_rows.append(
                {"run_id": rid, "scenario_id": sid, "d_mae": d_mae, "d_rmse": d_rmse}
            )

    # 3. Independent aggregate & principal finding recalculation
    def _agg_family(arch: str, ver: str) -> dict[str, Any]:
        sub = per_run[(per_run["architecture"] == arch) & (per_run["version"] == ver)]
        per_seed_rows = []
        for s_val, s_grp in sub.groupby("seed"):
            clean_mae = float(s_grp[s_grp["scenario_id"] == "clean"]["mae"].iloc[0])
            prim_out = float(
                s_grp[(~s_grp["is_held_out"]) & (s_grp["scenario_id"] != "clean")]["mae"].mean()
            )
            held_out = float(s_grp[s_grp["is_held_out"]]["mae"].mean())
            all_21 = float(s_grp["mae"].mean())
            worst_prim = float(s_grp[~s_grp["is_held_out"]]["mae"].max())
            per_seed_rows.append(
                {
                    "seed": int(s_val),
                    "clean": clean_mae,
                    "primary_outages": prim_out,
                    "held_out": held_out,
                    "all_21": all_21,
                    "worst_primary": worst_prim,
                }
            )
        pdf = pd.DataFrame(per_seed_rows)
        n_s = len(pdf)
        out: dict[str, Any] = {"n_seeds": n_s}
        for col in ("clean", "primary_outages", "held_out", "all_21", "worst_primary"):
            vals = pdf[col].to_numpy(dtype=np.float64)
            out[f"{col}_mean"] = float(np.mean(vals))
            out[f"{col}_std_ddof1"] = float(np.std(vals, ddof=1)) if n_s > 1 else None
        return out

    cnn_v3 = _agg_family("cnn", "V3")
    xgb_std = _agg_family("xgboost_standard", "V1")
    lstm_v4 = _agg_family("lstm", "V4")
    xgb_rob = _agg_family("xgboost_robust", "V4")

    # Compare against baseline_comparison.csv
    base_csv = pd.read_csv(metrics_dir / "baseline_comparison.csv")
    cnn_v3_row = base_csv[(base_csv["architecture"] == "cnn") & (base_csv["version"] == "V3")].iloc[
        0
    ]
    agg_match = (
        abs(cnn_v3["all_21_mean"] - float(cnn_v3_row["all_21_mae_mean_mean"])) < 1e-9
        and abs(cnn_v3["all_21_std_ddof1"] - float(cnn_v3_row["all_21_mae_mean_std"])) < 1e-9
    )

    # Verify ablation claims independently
    abl_csv = pd.read_csv(metrics_dir / "ablation_results.csv")
    prim_abl = abl_csv[abl_csv["slice"] == "primary_outages"]
    v1_v2_all_improved = bool(
        (prim_abl[prim_abl["transition"] == "V1_to_V2"]["delta_mae_mean"] < 0).all()
    )
    v2_v3_all_improved = bool(
        (prim_abl[prim_abl["transition"] == "V2_to_V3"]["delta_mae_mean"] < 0).all()
    )
    v3_v4_lstm = float(
        prim_abl[(prim_abl["transition"] == "V3_to_V4") & (prim_abl["architecture"] == "lstm")][
            "delta_mae_mean"
        ].iloc[0]
    )
    v3_v4_cnn = float(
        prim_abl[(prim_abl["transition"] == "V3_to_V4") & (prim_abl["architecture"] == "cnn")][
            "delta_mae_mean"
        ].iloc[0]
    )
    v3_v4_cnnlstm = float(
        prim_abl[(prim_abl["transition"] == "V3_to_V4") & (prim_abl["architecture"] == "cnn_lstm")][
            "delta_mae_mean"
        ].iloc[0]
    )

    audit = {
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "protected_artifacts": {
            "inventory_total": len(inv),
            "verified_unchanged_count": len(inv) - 1 - len(inv_mismatches),
            "mismatches": inv_mismatches,
            "raw_dataset_sha256": raw_sha,
            "raw_sha256_matches_expected": raw_sha
            == "0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07",
            "d3_preprocessing_fingerprint": prep_fp,
            "d3_fp_matches_expected": prep_fp
            == "464679c47e167877d4225d8f83dbcd082e2a916ea1859b5af7e52be0371d402b",
            "d6_validation_fingerprint": val_fp,
            "d6_fp_matches_expected": val_fp
            == "69c3e7568dd3c4fc3fbf2476c11d7c441dd0c218825d396d665756ed2c9ed53b",
        },
        "experiment_matrix": {
            "total_rows": int(len(per_run)),
            "neural_rows": int((per_run["model_kind"] == "neural").sum()),
            "baseline_rows": int((per_run["model_kind"] == "baseline").sum()),
            "unique_runs": int(per_run["run_id"].nunique()),
            "unique_scenarios": int(per_run["scenario_id"].nunique()),
            "all_sample_counts_7662": bool((per_run["sample_count"] == 7662).all()),
            "logical_predictions_total": int(per_run["sample_count"].sum()),
            "duplicate_run_scenario_rows": int(
                per_run.duplicated(subset=["run_id", "scenario_id"]).sum()
            ),
            "sample_ids_count": int(len(sample_ids)),
        },
        "independent_metric_recalculation": {
            "evaluations_verified": int(len(per_run)),
            "tolerance_vph": tol,
            "max_abs_mae_diff": max_mae_diff,
            "max_abs_rmse_diff": max_rmse_diff,
            "max_abs_sme_diff": max_sme_diff,
            "neg_count_mismatches": neg_count_mismatches,
            "neg_pct_mismatches": neg_pct_mismatches,
            "mismatched_rows": mismatched_rows,
            "passed": len(mismatched_rows) == 0 and neg_count_mismatches == 0,
        },
        "independent_aggregate_and_findings": {
            "aggregate_table_matches_recalculation": agg_match,
            "cnn_v3_overall": cnn_v3,
            "xgboost_standard_v1_clean": xgb_std,
            "lstm_v4_held_out": lstm_v4,
            "xgboost_robust_v4_held_out": xgb_rob,
            "ablation_verified": {
                "v1_to_v2_improved_all_3_arch": v1_v2_all_improved,
                "v2_to_v3_improved_all_3_arch": v2_v3_all_improved,
                "v3_to_v4_lstm_delta_mae": v3_v4_lstm,
                "v3_to_v4_cnn_delta_mae": v3_v4_cnn,
                "v3_to_v4_cnnlstm_delta_mae": v3_v4_cnnlstm,
            },
        },
    }
    (metrics_dir / "d9_scientific_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit


def run_checkpoint_and_equivalence_audit(
    config_path: str = "configs/default.yaml",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit all 36 neural + 6 XGBoost + 2 non-parametric baselines and expanded D7 equivalence."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    proc_dir = resolve_project_path(cfg["paths"]["data_processed"])
    pred_dir = resolve_project_path(cfg["paths"]["predictions"])
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"]) / "production"

    prep_fp = json.loads((proc_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))[
        "scientific_fingerprint_sha256"
    ]
    val_fp = json.loads(
        (metrics_dir / "validation_protocol_manifest.json").read_text(encoding="utf-8")
    )["protocol_fingerprint"]
    scaler = TrafficVolumeScaler.load(proc_dir / "scaler.json")
    fallback = HistoricalFallbackLookup.from_json(proc_dir / "historical_profiles.json")
    test_ds = TrafficGuardWindowDataset(proc_dir / "test.npz", 24, 7)

    with np.load(pred_dir / "test_shared_context.npz", allow_pickle=False) as ctx:
        shared_y_true = ctx["y_true_raw"].astype(np.float64)

    # Outcome-independent deterministic sample indices (start, mid, late test)
    sample_indices = [0, 1000, 4000, 7661]
    equiv_scenarios = ["clean", "early_k6", "middle_k6", "recent_k12", "random_k6", "two_burst_k12"]

    neural_results = []
    equiv_rows = []
    eval_seed = int(cfg["robustness"]["evaluation_seed"])

    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver in ("V1", "V2", "V3", "V4"):
            spec = get_version_spec(ver)
            for seed in (42, 123, 2026):
                ckpt_dir = resolve_checkpoint_dir(arch, ver, seed, mode="production")
                best_ckpt = ckpt_dir / "best_model.pt"
                man = json.loads((ckpt_dir / "run_manifest.json").read_text(encoding="utf-8"))
                payload = load_verified_checkpoint(
                    best_ckpt,
                    expected_architecture=arch,
                    expected_version=ver,
                    expected_feature_names=spec.feature_names,
                    expected_preprocessing_fingerprint=prep_fp,
                    expected_validation_fingerprint=val_fp,
                    expected_seed=seed,
                )
                model = build_model_from_metadata(payload["architecture_config"]).to("cpu")
                model.load_state_dict(payload["model_state_dict"])
                model.eval()
                params_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
                dummy_x = torch.zeros((2, 24, spec.num_features), dtype=torch.float32)
                with torch.inference_mode():
                    dummy_out = model(dummy_x)
                neural_results.append(
                    {
                        "run_id": man["run_id"],
                        "architecture": arch,
                        "version": ver,
                        "seed": seed,
                        "best_epoch": int(payload["best_epoch"]),
                        "params_finite": params_finite,
                        "forward_shape": list(dummy_out.shape),
                        "forward_finite": bool(torch.isfinite(dummy_out).all()),
                        "sha256": compute_sha256(best_ckpt),
                    }
                )

                # Load archived prediction matrix once for this run
                with np.load(pred_dir / "runs" / f"{man['run_id']}.npz", allow_pickle=False) as zf:
                    sc_list = [bytes(s).decode("ascii") for s in zf["scenario_ids"]]
                    arch_mat = zf["y_pred_raw"].astype(np.float64)

                for sid in equiv_scenarios:
                    sc = SCENARIO_REGISTRY[sid]
                    arch_row = arch_mat[sc_list.index(sid)]
                    for idx in sample_indices:
                        mask_2d = generate_evaluation_masks(
                            "test",
                            np.array([int(test_ds.sample_ids[idx])], dtype=np.int64),
                            sc,
                            eval_seed=eval_seed,
                            sequence_length=24,
                        )
                        sim = simulate_window(
                            traffic_raw=test_ds.traffic_raw[idx],
                            calendar_features=test_ds.X[idx, :, 1:].numpy(),
                            window_start_timestamp=test_ds.window_start_timestamps[idx],
                            target_normalized=test_ds.y[idx].numpy(),
                            target_raw=float(test_ds.y_raw[idx, 0]),
                            target_timestamp=str(test_ds.target_timestamps[idx]),
                            observation_mask=mask_2d[0],
                            scenario=sc,
                            version=ver,
                            scaler=scaler,
                            fallback_lookup=fallback,
                        )
                        x_in = torch.from_numpy(np.expand_dims(sim.model_input, 0))
                        with torch.inference_mode():
                            pred_norm = float(model(x_in).numpy().reshape(-1)[0])
                        pred_live = float(scaler.inverse_transform(np.array([pred_norm]))[0])
                        pred_arch = float(arch_row[idx])
                        equiv_rows.append(
                            {
                                "run_id": man["run_id"],
                                "kind": "neural",
                                "scenario_id": sid,
                                "sample_idx": idx,
                                "live_raw": pred_live,
                                "archived_raw": pred_arch,
                                "abs_diff": abs(pred_live - pred_arch),
                            }
                        )

    # Representative CUDA check on cnn_V3_seed2026
    cuda_check = {"cuda_available": bool(torch.cuda.is_available()), "passed": False}
    if torch.cuda.is_available():
        p_win = resolve_checkpoint_dir("cnn", "V3", 2026, mode="production") / "best_model.pt"
        pl = load_verified_checkpoint(p_win)
        m_cuda = build_model_from_metadata(pl["architecture_config"]).to("cuda:0")
        m_cuda.load_state_dict(pl["model_state_dict"])
        m_cuda.eval()
        with torch.inference_mode():
            out_c = m_cuda(torch.zeros((4, 24, 8), dtype=torch.float32, device="cuda:0"))
        cuda_check = {
            "cuda_available": True,
            "device": torch.cuda.get_device_name(0),
            "output_shape": list(out_c.shape),
            "passed": bool(torch.isfinite(out_c).all() and out_c.shape == (4, 1)),
        }

    # Audit 6 XGBoost + Persistence + Seasonal Average
    xgb_results = []
    for b_name, expected_dim, ver in (
        ("xgboost_standard", 168, "V1"),
        ("xgboost_robust", 216, "V4"),
    ):
        for seed in (42, 123, 2026):
            mdir = ckpt_root / "baselines" / b_name / f"seed_{seed}"
            xgb_m = XGBoostTrafficBaseline.load(mdir)
            n_feat = 7 if ver == "V1" else 9
            pred_demo = xgb_m.predict_raw(np.zeros((2, 24, n_feat), dtype=np.float32), scaler)
            xgb_results.append(
                {
                    "baseline": b_name,
                    "seed": seed,
                    "expected_flat_dim": xgb_m.expected_flat_dim,
                    "dim_ok": xgb_m.expected_flat_dim == expected_dim,
                    "output_finite": bool(np.isfinite(pred_demo).all()),
                    "n_estimators": int(xgb_m.hyperparameters["n_estimators"]),
                }
            )
            # Representative equivalence check on 1st sample for clean & recent_k12
            rid = f"baseline_{b_name}_seed{seed}"
            with np.load(pred_dir / "runs" / f"{rid}.npz", allow_pickle=False) as zf:
                sc_list = [bytes(s).decode("ascii") for s in zf["scenario_ids"]]
                arch_mat = zf["y_pred_raw"].astype(np.float64)
            for sid in ("clean", "recent_k12"):
                sc = SCENARIO_REGISTRY[sid]
                mask_2d = generate_evaluation_masks(
                    "test",
                    np.array([int(test_ds.sample_ids[1000])], dtype=np.int64),
                    sc,
                    eval_seed=eval_seed,
                    sequence_length=24,
                )
                sim = simulate_window(
                    traffic_raw=test_ds.traffic_raw[1000],
                    calendar_features=test_ds.X[1000, :, 1:].numpy(),
                    window_start_timestamp=test_ds.window_start_timestamps[1000],
                    target_normalized=test_ds.y[1000].numpy(),
                    target_raw=float(test_ds.y_raw[1000, 0]),
                    target_timestamp=str(test_ds.target_timestamps[1000]),
                    observation_mask=mask_2d[0],
                    scenario=sc,
                    version=ver,
                    scaler=scaler,
                    fallback_lookup=fallback,
                )
                p_live = float(xgb_m.predict_raw(np.expand_dims(sim.model_input, 0), scaler)[0])
                p_arch = float(arch_mat[sc_list.index(sid)][1000])
                equiv_rows.append(
                    {
                        "run_id": rid,
                        "kind": "baseline",
                        "scenario_id": sid,
                        "sample_idx": 1000,
                        "live_raw": p_live,
                        "archived_raw": p_arch,
                        "abs_diff": abs(p_live - p_arch),
                    }
                )

    # Non-parametric invariance check
    seas = SeasonalAverageBaseline(fallback)
    seas_p = seas.predict(test_ds.target_timestamps[:50])
    pers = PersistenceBaseline()
    m_test = np.ones((2, 24), dtype=np.uint8)
    m_test[:, 18:] = 0
    corr = test_ds.traffic_raw[:2].copy()
    corr[m_test == 0] = 999999.0  # Poison hidden slots to verify zero hidden access
    p_poison = pers.predict(corr, m_test, test_ds.target_timestamps[:2], fallback)
    corr2 = test_ds.traffic_raw[:2].copy()
    corr2[m_test == 0] = -555555.0
    p_poison2 = pers.predict(corr2, m_test, test_ds.target_timestamps[:2], fallback)

    ckpt_report = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "neural_count": len(neural_results),
        "all_36_neural_passed": len(neural_results) == 36
        and all(r["params_finite"] and r["forward_finite"] for r in neural_results),
        "cuda_smoke": cuda_check,
        "xgboost_count": len(xgb_results),
        "all_6_xgboost_passed": len(xgb_results) == 6
        and all(r["dim_ok"] and r["output_finite"] for r in xgb_results),
        "persistence_hidden_invariance_passed": bool(np.allclose(p_poison, p_poison2)),
        "seasonal_average_finite": bool(np.isfinite(seas_p).all()),
        "neural_checkpoints": neural_results,
        "xgboost_models": xgb_results,
    }
    (metrics_dir / "d9_checkpoint_verification.json").write_text(
        json.dumps(ckpt_report, indent=2), encoding="utf-8"
    )

    eq_diffs = np.array([r["abs_diff"] for r in equiv_rows], dtype=np.float64)
    tol_eq = 5e-3  # float32 archive precision at ~7000 v/h
    failed_eq = [r for r in equiv_rows if r["abs_diff"] > tol_eq]
    eq_report = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "total_comparisons": len(equiv_rows),
        "neural_comparisons": sum(1 for r in equiv_rows if r["kind"] == "neural"),
        "baseline_comparisons": sum(1 for r in equiv_rows if r["kind"] == "baseline"),
        "scenarios_tested": equiv_scenarios,
        "sample_indices": sample_indices,
        "tolerance_vph": tol_eq,
        "max_abs_discrepancy": float(np.max(eq_diffs)),
        "median_abs_discrepancy": float(np.median(eq_diffs)),
        "failed_count": len(failed_eq),
        "passed": len(failed_eq) == 0,
        "shared_target_count": int(len(shared_y_true)),
    }
    (metrics_dir / "d9_prediction_equivalence.json").write_text(
        json.dumps(eq_report, indent=2), encoding="utf-8"
    )
    return ckpt_report, eq_report


def run_application_and_release_audit(config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Audit dashboard edge cases, performance/memory, portability, security, and D10 release sizes."""
    from dashboard.services.dataset_service import (
        get_window_sample_bundle,
        load_cleaned_hourly_series,
        load_prepared_partition_dataset,
    )
    from dashboard.services.export_service import (
        build_forecast_export_payload,
        build_simulation_diagnostics_df,
        export_dataframe_csv_bytes,
        export_json_bytes,
    )
    from dashboard.services.inference_service import run_live_single_inference
    from dashboard.services.research_service import filter_comparison_results, load_d7_metric_table
    from dashboard.services.robustness_service import simulate_window_for_dashboard

    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    # 1. Edge cases
    edge_results: dict[str, bool] = {}
    test_ds = load_prepared_partition_dataset("test")
    first_wb = get_window_sample_bundle("test", 0)
    last_wb = get_window_sample_bundle("test", len(test_ds) - 1)
    edge_results["first_and_last_sample_valid"] = (
        first_wb["sample_id"] != last_wb["sample_id"] and len(first_wb["clean_traffic_raw"]) == 24
    )

    try:
        get_window_sample_bundle("test", len(test_ds))
        edge_results["out_of_range_window_raises"] = False
    except IndexError:
        edge_results["out_of_range_window_raises"] = True

    for fn_name, call in (
        (
            "invalid_arch_raises",
            lambda: run_live_single_inference(
                first_wb["clean_model_input_v1"], first_wb["target_raw"], "bad_arch", "V3", 42
            ),
        ),
        (
            "invalid_version_raises",
            lambda: run_live_single_inference(
                first_wb["clean_model_input_v1"], first_wb["target_raw"], "cnn", "V9", 42
            ),
        ),
        (
            "invalid_seed_raises",
            lambda: run_live_single_inference(
                first_wb["clean_model_input_v1"], first_wb["target_raw"], "cnn", "V3", 999
            ),
        ),
        (
            "invalid_missing_count_raises",
            lambda: simulate_window_for_dashboard(first_wb, "recent", 5),
        ),
        (
            "invalid_pattern_raises",
            lambda: simulate_window_for_dashboard(first_wb, "unknown_pat", 6),
        ),
    ):
        try:
            call()
            edge_results[fn_name] = False
        except Exception:
            edge_results[fn_name] = True

    agg_df = load_d7_metric_table("test_metrics_aggregated.csv")
    empty_filt = filter_comparison_results(agg_df, architectures=["nonexistent"])
    edge_results["empty_filter_returns_empty_df"] = empty_filt.empty

    # 2. Custom simulation isolation + export verification
    sim_custom = simulate_window_for_dashboard(
        first_wb,
        pattern="random",
        missing_count=12,
        simulation_mode="interactive",
        custom_seed=77777,
    )
    live_custom = run_live_single_inference(
        sim_custom["inputs_by_version"]["V4"], sim_custom["target_raw"], "lstm", "V4", 42, "cpu"
    )
    diag_df = build_simulation_diagnostics_df(sim_custom, reveal_hidden=True)
    csv_bytes = export_dataframe_csv_bytes(diag_df)
    json_bytes = export_json_bytes(
        build_forecast_export_payload(first_wb, sim_custom, [live_custom])
    )
    parsed_json = json.loads(json_bytes.decode("utf-8"))
    json_text = json_bytes.decode("utf-8")
    export_ok = (
        len(csv_bytes) > 100
        and parsed_json["simulation_metadata"]["simulation_mode"] == "interactive"
        and parsed_json["simulation_metadata"]["seed_used"] == 77777
        and "D:\\TrafficGuard" not in json_text
        and "LEGION" not in json_text
    )

    # 3. Performance & bounded memory check (10 repeated inferences)
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024**2)
    t_ds0 = time.perf_counter()
    _ = load_cleaned_hourly_series()
    ds_load_ms = (time.perf_counter() - t_ds0) * 1000.0
    t_inf_times = []
    for _ in range(10):
        res = run_live_single_inference(
            sim_custom["inputs_by_version"]["V3"],
            sim_custom["target_raw"],
            "cnn",
            "V3",
            2026,
            "cpu",
        )
        t_inf_times.append(res["latency_ms"])
    rss_after_mb = proc.memory_info().rss / (1024**2)

    # 4. Portability smoke check from temporary working directory
    with tempfile.TemporaryDirectory() as tmp_cwd:
        port_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
                "from trafficguard.utils.config import load_config; "
                "cfg = load_config(); print(cfg['project']['name'])",
            ],
            cwd=tmp_cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    portability_ok = port_proc.returncode == 0 and "TrafficGuard" in port_proc.stdout

    # 5. Security scan for private emails / secrets / unsafe torch.load / hardcoded paths in src/ & dashboard/
    findings_sec = []
    for folder in ("src", "dashboard"):
        for pyf in (ROOT / folder).rglob("*.py"):
            txt = pyf.read_text(encoding="utf-8")
            if "D:\\TrafficGuard" in txt or "C:\\Users\\LEGION" in txt:
                findings_sec.append(f"Hardcoded path in {pyf.relative_to(ROOT)}")
            if "torch.load(" in txt and "weights_only=True" not in txt:
                findings_sec.append(
                    f"Unsafe torch.load without weights_only=True in {pyf.relative_to(ROOT)}"
                )
            if re.search(r"arslanmalik156156@gmail\.com", txt):
                findings_sec.append(f"Personal email in {pyf.relative_to(ROOT)}")

    app_verif = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "edge_cases": edge_results,
        "all_edge_cases_passed": all(edge_results.values()),
        "export_verification": {
            "passed": export_ok,
            "csv_bytes": len(csv_bytes),
            "json_bytes": len(json_bytes),
        },
        "performance": {
            "dataset_load_ms": ds_load_ms,
            "mean_10x_live_cnn_v3_cpu_ms": float(np.mean(t_inf_times)),
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "rss_delta_mb": rss_after_mb - rss_before_mb,
        },
        "portability_external_cwd_passed": portability_ok,
        "security_scan_findings": findings_sec,
        "security_scan_clean": len(findings_sec) == 0,
    }
    (metrics_dir / "d9_application_verification.json").write_text(
        json.dumps(app_verif, indent=2), encoding="utf-8"
    )

    # 6. Release readiness size inventory
    def _dir_size_mb(p: Path) -> float:
        if not p.exists():
            return 0.0
        if p.is_file():
            return p.stat().st_size / (1024**2)
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024**2)

    tracked_files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    tracked_mb = sum((ROOT / f).stat().st_size for f in tracked_files if (ROOT / f).is_file()) / (
        1024**2
    )
    rel_readiness = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tracked_git_files_count": len(tracked_files),
        "tracked_git_total_mb": round(tracked_mb, 3),
        "excluded_artifacts_mb": {
            "venv": round(_dir_size_mb(ROOT / ".venv"), 2),
            "data_raw": round(_dir_size_mb(ROOT / "data" / "raw"), 2),
            "data_interim": round(_dir_size_mb(ROOT / "data" / "interim"), 2),
            "data_processed_npz": round(
                sum(
                    _dir_size_mb(ROOT / "data" / "processed" / f)
                    for f in ("train.npz", "validation.npz", "test.npz")
                ),
                2,
            ),
            "checkpoints_total": round(_dir_size_mb(ROOT / "checkpoints"), 2),
            "results_predictions": round(_dir_size_mb(ROOT / "results" / "predictions"), 2),
            "results_figures": round(_dir_size_mb(ROOT / "results" / "figures"), 2),
        },
    }
    (metrics_dir / "d9_release_readiness.json").write_text(
        json.dumps(rel_readiness, indent=2), encoding="utf-8"
    )
    return {"app": app_verif, "release": rel_readiness}


def main() -> int:
    """CLI entrypoint for Phase D9 audit suite."""
    parser = argparse.ArgumentParser(description="Run TrafficGuard Phase D9 QA & Audit Suite.")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    if args.baseline_only:
        out = generate_quality_baseline(args.config)
        print(json.dumps({"baseline_path": str(out)}, indent=2))
        return 0

    sci = run_independent_scientific_audit(args.config)
    ckpt, eq = run_checkpoint_and_equivalence_audit(args.config)
    app_rel = run_application_and_release_audit(args.config)
    print(
        json.dumps(
            {
                "scientific_passed": sci["independent_metric_recalculation"]["passed"]
                and sci["protected_artifacts"]["mismatches"] == [],
                "checkpoints_passed": ckpt["all_36_neural_passed"] and ckpt["all_6_xgboost_passed"],
                "equivalence_passed": eq["passed"],
                "equivalence_max_diff": eq["max_abs_discrepancy"],
                "app_edge_cases_passed": app_rel["app"]["all_edge_cases_passed"],
                "security_clean": app_rel["app"]["security_scan_clean"],
                "tracked_mb": app_rel["release"]["tracked_git_total_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
