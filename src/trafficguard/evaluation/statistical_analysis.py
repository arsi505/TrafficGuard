"""Error decomposition, statistical win counts, and finalized model inference benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.evaluation.baselines import (
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
)
from trafficguard.evaluation.result_store import load_run_predictions, load_test_shared_context
from trafficguard.models.factory import build_model_from_metadata
from trafficguard.models.inspection import count_parameters
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.scenarios import generate_evaluation_masks, get_scenario
from trafficguard.robustness.simulator import simulate_batch_vectorized
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import resolve_checkpoint_dir
from trafficguard.utils.config import load_config, resolve_project_path


def _paired_seed_comparison(
    macro_runs: pd.DataFrame,
    left_filter: tuple[str, str],
    right_filter: tuple[str, str],
    metric_col: str,
) -> dict[str, Any]:
    """Compare two configurations across matched random seeds without overlapping-window p-values."""
    l_arch, l_ver = left_filter
    r_arch, r_ver = right_filter
    l_df = macro_runs[
        (macro_runs["architecture"] == l_arch) & (macro_runs["version"] == l_ver)
    ].set_index("seed")
    r_df = macro_runs[
        (macro_runs["architecture"] == r_arch) & (macro_runs["version"] == r_ver)
    ].set_index("seed")

    common_seeds = sorted(set(l_df.index) & set(r_df.index))
    deltas = np.array(
        [float(l_df.loc[s, metric_col]) - float(r_df.loc[s, metric_col]) for s in common_seeds],
        dtype=np.float64,
    )
    return {
        "left": f"{l_arch}_{l_ver}",
        "right": f"{r_arch}_{r_ver}",
        "metric": metric_col,
        "seeds": [int(s) for s in common_seeds],
        "left_mean": float(l_df.loc[common_seeds, metric_col].mean()),
        "left_std": float(np.std(l_df.loc[common_seeds, metric_col].to_numpy(), ddof=1)),
        "right_mean": float(r_df.loc[common_seeds, metric_col].mean()),
        "right_std": float(np.std(r_df.loc[common_seeds, metric_col].to_numpy(), ddof=1)),
        "mean_delta_left_minus_right": float(np.mean(deltas)),
        "std_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
        "left_seed_wins": int((deltas < 0.0).sum()),
        "total_seeds": int(len(common_seeds)),
    }


def compute_temporal_error_analysis(
    per_run_df: pd.DataFrame,
    macro_runs: pd.DataFrame,
    config_path: str | Path = "configs/default.yaml",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Decompose test errors by hour-of-day, weekend/weekday, quantiles, and non-overlapping stride-24 check."""
    cfg = load_config(config_path)
    predictions_dir = resolve_project_path(cfg["paths"]["predictions"])
    shared = load_test_shared_context(predictions_dir=predictions_dir, config_path=config_path)
    y_true = shared["y_true_raw"]
    ts = pd.DatetimeIndex(shared["target_timestamps"])
    hours = ts.hour.to_numpy()
    is_weekend = np.asarray(ts.dayofweek >= 5, dtype=bool)

    # Select canonical seed-42 runs for neural V1/V4 + XGBoost + non-parametric baselines across representative scenarios.
    selected_specs: list[tuple[str, str]] = []
    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver in ("V1", "V4"):
            match = per_run_df[
                (per_run_df["architecture"] == arch)
                & (per_run_df["version"] == ver)
                & (per_run_df["seed"] == 42)
            ]
            if not match.empty:
                selected_specs.append((f"{arch}_{ver}_seed42", str(match["run_id"].iloc[0])))
    selected_specs.extend(
        [
            ("persistence", "baseline_persistence"),
            ("seasonal_average", "baseline_seasonal_average"),
            ("xgboost_standard_seed42", "baseline_xgboost_standard_seed42"),
            ("xgboost_robust_seed42", "baseline_xgboost_robust_seed42"),
        ]
    )

    scenarios_to_profile = ["clean", "recent_k6", "recent_k12", "two_burst_k12"]
    rows: list[dict[str, Any]] = []
    stride24_idx = np.arange(0, len(y_true), 24)
    worst_windows_summary: dict[str, Any] = {}

    for label, run_id in selected_specs:
        for sid in scenarios_to_profile:
            y_pred = load_run_predictions(run_id, scenario_id=sid, predictions_dir=predictions_dir)[
                "y_pred_raw"
            ]
            abs_err = np.abs(y_pred - y_true)
            signed_err = y_pred - y_true

            # Hourly breakdown
            for hr in range(24):
                mask = hours == hr
                rows.append(
                    {
                        "model_label": label,
                        "run_id": run_id,
                        "scenario_id": sid,
                        "segment_type": "hour_of_day",
                        "segment_value": f"{hr:02d}:00",
                        "sample_count": int(mask.sum()),
                        "mae": float(np.mean(abs_err[mask])),
                        "rmse": float(np.sqrt(np.mean(signed_err[mask] ** 2))),
                        "p90_abs_error": float(np.percentile(abs_err[mask], 90)),
                    }
                )

            # Weekday vs Weekend + Peak (07-09, 16-18) vs Off-peak
            for seg_name, mask in (
                ("weekday", ~is_weekend),
                ("weekend", is_weekend),
                ("peak_commute", np.isin(hours, [7, 8, 9, 16, 17, 18])),
                ("off_peak", ~np.isin(hours, [7, 8, 9, 16, 17, 18])),
                ("non_overlapping_stride24", np.isin(np.arange(len(y_true)), stride24_idx)),
            ):
                rows.append(
                    {
                        "model_label": label,
                        "run_id": run_id,
                        "scenario_id": sid,
                        "segment_type": "regime",
                        "segment_value": seg_name,
                        "sample_count": int(mask.sum()),
                        "mae": float(np.mean(abs_err[mask])),
                        "rmse": float(np.sqrt(np.mean(signed_err[mask] ** 2))),
                        "p90_abs_error": float(np.percentile(abs_err[mask], 90)),
                    }
                )

            if label == "cnn_lstm_V4_seed42" and sid in {"clean", "recent_k12", "two_burst_k12"}:
                top_idx = np.argsort(abs_err)[-5:][::-1]
                worst_windows_summary[sid] = [
                    {
                        "sample_idx": int(i),
                        "sample_id": int(shared["sample_ids"][i]),
                        "target_timestamp": str(ts[i]),
                        "y_true": float(y_true[i]),
                        "y_pred": float(y_pred[i]),
                        "abs_error": float(abs_err[i]),
                    }
                    for i in top_idx
                ]

    pairwise = {
        "cnn_lstm_v4_vs_cnn_lstm_v1_primary_outage": _paired_seed_comparison(
            macro_runs, ("cnn_lstm", "V4"), ("cnn_lstm", "V1"), "primary_outage_mae_mean"
        ),
        "cnn_lstm_v4_vs_lstm_v4_primary_outage": _paired_seed_comparison(
            macro_runs, ("cnn_lstm", "V4"), ("lstm", "V4"), "primary_outage_mae_mean"
        ),
        "cnn_lstm_v4_vs_cnn_v4_primary_outage": _paired_seed_comparison(
            macro_runs, ("cnn_lstm", "V4"), ("cnn", "V4"), "primary_outage_mae_mean"
        ),
        "cnn_lstm_v4_vs_xgboost_robust_all21": _paired_seed_comparison(
            macro_runs, ("cnn_lstm", "V4"), ("xgboost_robust", "V4"), "all_21_mae_mean"
        ),
        "cnn_lstm_v4_vs_lstm_v4_held_out": _paired_seed_comparison(
            macro_runs, ("cnn_lstm", "V4"), ("lstm", "V4"), "held_out_mae_mean"
        ),
    }

    return pd.DataFrame(rows), {
        "pairwise_seed_comparisons": pairwise,
        "worst_windows_cnn_lstm_v4_seed42": worst_windows_summary,
        "autocorrelation_note": (
            "Test windows advance by 1 hour with 23-hour overlap; therefore seed-level metrics (N=3 paired seeds) "
            "and stride-24 non-overlapping sensitivity checks are reported rather than naive N=7662 p-values."
        ),
    }


def benchmark_finalized_models(
    config_path: str | Path = "configs/default.yaml",
    seed: int = 42,
    repeats: int = 20,
) -> pd.DataFrame:
    """Benchmark finalized V4 seed-42 neural models (CPU & CUDA) and conventional baselines."""
    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"])
    seq_len = int(cfg["forecasting"]["sequence_length"])
    eval_seed = int(cfg["robustness"]["evaluation_seed"])

    test_base = TrafficGuardWindowDataset(
        processed_dir / "test.npz",
        expected_sequence_length=seq_len,
        expected_num_features=7,
    )
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
    sc = get_scenario("recent_k6")

    # Use first 128 samples for deterministic timing batches + full 7662 for end-to-end vs pure.
    n_bench = 128
    sample_ids_sub = test_base.sample_ids[:n_bench]
    traffic_sub = test_base.traffic_raw[:n_bench]
    cal_sub = test_base.X[:n_bench, :, 1:].numpy().astype(np.float32, copy=True)
    fb_sub = fallback.precompute_window_fallbacks(
        test_base.window_start_timestamps[:n_bench], sequence_length=seq_len
    )
    masks_sub = generate_evaluation_masks(
        "test", sample_ids_sub, sc, eval_seed=eval_seed, sequence_length=seq_len
    )

    t_feat_start = time.perf_counter()
    for _ in range(5):
        x_v4_sub, corr_raw_sub, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=traffic_sub,
            calendar_tensor=cal_sub,
            masks=masks_sub,
            fallback_matrix=fb_sub,
            scaler=scaler,
            version="V4",
        )
    feat_batch_ms = ((time.perf_counter() - t_feat_start) / 5.0) * 1000.0

    rows: list[dict[str, Any]] = []
    devices_to_test = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])

    for arch in ("cnn", "lstm", "cnn_lstm"):
        ckpt_path = resolve_checkpoint_dir(arch, "V4", seed, mode="production") / "best_model.pt"
        payload = load_verified_checkpoint(ckpt_path)
        size_kb = ckpt_path.stat().st_size / 1024.0
        for dev_str in devices_to_test:
            dev = torch.device(dev_str)
            model = build_model_from_metadata(payload["architecture_config"]).to(dev)
            model.load_state_dict(payload["model_state_dict"])
            model.eval()
            params = count_parameters(model)

            x_single = torch.from_numpy(x_v4_sub[:1]).to(dev)
            x_batch = torch.from_numpy(x_v4_sub).to(dev)

            with torch.inference_mode():
                # Warmup
                for _ in range(3):
                    _ = model(x_single)
                    _ = model(x_batch)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(dev)

                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = model(x_single)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                single_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

                t1 = time.perf_counter()
                for _ in range(repeats):
                    _ = model(x_batch)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                batch128_ms = ((time.perf_counter() - t1) / repeats) * 1000.0
                peak_mb = (
                    float(torch.cuda.max_memory_allocated(dev) / (1024**2))
                    if dev.type == "cuda"
                    else None
                )

            rows.append(
                {
                    "model_name": f"{arch}_V4",
                    "model_kind": "neural",
                    "device": dev_str,
                    "parameter_count": int(params["total_parameters"]),
                    "artifact_size_kb": float(size_kb),
                    "pure_single_sample_ms": float(single_ms),
                    "pure_batch128_ms": float(batch128_ms),
                    "feature_prep_batch128_ms": float(feat_batch_ms),
                    "end_to_end_batch128_ms": float(batch128_ms + feat_batch_ms),
                    "throughput_samples_per_sec_batch128": float(128.0 / (batch128_ms / 1000.0)),
                    "peak_cuda_memory_mb": peak_mb,
                }
            )
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # Conventional baselines on CPU.
    for b_name, ver in (("xgboost_standard", "V1"), ("xgboost_robust", "V4")):
        model_dir = ckpt_root / "production" / "baselines" / b_name / f"seed_{seed}"
        xgb_m = XGBoostTrafficBaseline.load(model_dir)
        size_kb = (model_dir / "xgb_model.json").stat().st_size / 1024.0
        x_np = x_v4_sub[:, :, :7] if ver == "V1" else x_v4_sub
        x1 = x_np[:1]

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = xgb_m.predict_raw(x1, scaler)
        single_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

        t1 = time.perf_counter()
        for _ in range(repeats):
            _ = xgb_m.predict_raw(x_np, scaler)
        batch_ms = ((time.perf_counter() - t1) / repeats) * 1000.0
        rows.append(
            {
                "model_name": f"{b_name}_{ver}",
                "model_kind": "baseline",
                "device": "cpu",
                "parameter_count": int(xgb_m.hyperparameters["n_estimators"]),
                "artifact_size_kb": float(size_kb),
                "pure_single_sample_ms": float(single_ms),
                "pure_batch128_ms": float(batch_ms),
                "feature_prep_batch128_ms": float(feat_batch_ms),
                "end_to_end_batch128_ms": float(batch_ms + feat_batch_ms),
                "throughput_samples_per_sec_batch128": float(128.0 / (batch_ms / 1000.0)),
                "peak_cuda_memory_mb": None,
            }
        )

    pers = PersistenceBaseline()
    t1 = time.perf_counter()
    for _ in range(repeats):
        _ = pers.predict(corr_raw_sub, masks_sub, test_base.target_timestamps[:n_bench], fallback)
    pers_ms = ((time.perf_counter() - t1) / repeats) * 1000.0
    rows.append(
        {
            "model_name": "persistence",
            "model_kind": "baseline",
            "device": "cpu",
            "parameter_count": 0,
            "artifact_size_kb": 0.0,
            "pure_single_sample_ms": float(pers_ms / n_bench),
            "pure_batch128_ms": float(pers_ms),
            "feature_prep_batch128_ms": 0.0,
            "end_to_end_batch128_ms": float(pers_ms),
            "throughput_samples_per_sec_batch128": float(128.0 / (pers_ms / 1000.0)),
            "peak_cuda_memory_mb": None,
        }
    )

    seas = SeasonalAverageBaseline(fallback)
    t1 = time.perf_counter()
    for _ in range(repeats):
        _ = seas.predict(test_base.target_timestamps[:n_bench])
    seas_ms = ((time.perf_counter() - t1) / repeats) * 1000.0
    rows.append(
        {
            "model_name": "seasonal_average",
            "model_kind": "baseline",
            "device": "cpu",
            "parameter_count": 168,
            "artifact_size_kb": (processed_dir / "historical_profiles.json").stat().st_size
            / 1024.0,
            "pure_single_sample_ms": float(seas_ms / n_bench),
            "pure_batch128_ms": float(seas_ms),
            "feature_prep_batch128_ms": 0.0,
            "end_to_end_batch128_ms": float(seas_ms),
            "throughput_samples_per_sec_batch128": float(128.0 / (seas_ms / 1000.0)),
            "peak_cuda_memory_mb": None,
        }
    )

    return pd.DataFrame(rows)


def check_verify_sanity(val_pred_check: Path) -> bool:
    """Placeholder helper ensuring valid JSON existence."""
    return val_pred_check.is_file() and bool(json.loads(val_pred_check.read_text(encoding="utf-8")))
