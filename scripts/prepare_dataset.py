"""Production D3 preprocessing pipeline entrypoint for TrafficGuard."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil
import torch

from trafficguard.data.audit import count_feasible_windows
from trafficguard.data.dataset import TrafficGuardWindowDataset, create_dataloader
from trafficguard.data.download import compute_sha256
from trafficguard.data.eda import generate_preprocessing_figures
from trafficguard.data.features import STANDARD_FEATURE_ORDER
from trafficguard.data.preprocessing import load_and_clean_dataset
from trafficguard.data.scaling import (
    TrafficVolumeScaler,
    compute_historical_profiles,
    save_historical_profiles,
)
from trafficguard.data.splitting import split_chronologically
from trafficguard.data.windowing import build_sliding_windows, save_partition_npz
from trafficguard.utils.config import (
    configure_logging,
    get_project_root,
    load_config,
    resolve_project_path,
)

logger = logging.getLogger(__name__)


def _get_git_revision(project_root: Path) -> str | None:
    """Return current HEAD commit SHA if available without failing in non-git environments."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _compute_scientific_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint over scientific inputs/outputs."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def run_preprocessing_pipeline(
    config_path: str | Path = "configs/default.yaml",
    generate_plots: bool = True,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end D3 cleaning, splitting, scaling, windowing, and verification."""
    t0 = time.perf_counter()
    project_root = get_project_root()
    cfg = load_config(config_path)

    raw_path = (
        resolve_project_path(cfg["paths"]["data_raw"], project_root)
        / cfg["dataset"]["expected_filename"]
    )
    interim_dir = resolve_project_path(cfg["paths"]["data_interim"], project_root)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"], project_root)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"], project_root)
    figures_dir = resolve_project_path(cfg["paths"]["figures"], project_root) / "preprocessing"

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    source_sha_before = compute_sha256(raw_path)

    # 1. Clean & consolidate timestamps without synthetic imputation
    cleaned_csv_path = interim_dir / "traffic_cleaned.csv"
    cleaned_df, cleaning_report = load_and_clean_dataset(
        raw_dataset_path=raw_path,
        interim_output_path=cleaned_csv_path,
    )

    # 2. Chronological split (60 / 20 / 20)
    split_cfg = cfg["splitting"]
    split_manifest_path = processed_dir / "split_manifest.json"
    splits = split_chronologically(
        cleaned_df=cleaned_df,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        manifest_output_path=split_manifest_path,
    )

    # 3. Training-only scaler & historical fallback profiles
    scaler = TrafficVolumeScaler.fit(
        train_df=splits.train,
        source_dataset_sha256=source_sha_before,
        config_version="D3",
    )
    scaler_path = scaler.save(processed_dir / "scaler.json")

    profiles = compute_historical_profiles(
        train_df=splits.train,
        source_dataset_sha256=source_sha_before,
    )
    profiles_path = save_historical_profiles(
        profiles=profiles,
        path=processed_dir / "historical_profiles.json",
    )

    # 4. Sliding-window generation per partition (L=24, H=1)
    seq_len = int(cfg["forecasting"]["sequence_length"])
    horizon = int(cfg["forecasting"]["forecast_horizon"])
    feature_order = tuple(cfg["features"]["standard_features"])
    if feature_order != STANDARD_FEATURE_ORDER:
        raise ValueError(f"Config standard_features {feature_order} != {STANDARD_FEATURE_ORDER}")

    train_arrays = build_sliding_windows(
        splits.train,
        scaler=scaler,
        sequence_length=seq_len,
        horizon=horizon,
        feature_order=feature_order,
    )
    val_arrays = build_sliding_windows(
        splits.validation,
        scaler=scaler,
        sequence_length=seq_len,
        horizon=horizon,
        feature_order=feature_order,
    )
    test_arrays = build_sliding_windows(
        splits.test,
        scaler=scaler,
        sequence_length=seq_len,
        horizon=horizon,
        feature_order=feature_order,
    )

    train_npz = save_partition_npz(train_arrays, processed_dir / "train.npz")
    val_npz = save_partition_npz(val_arrays, processed_dir / "validation.npz")
    test_npz = save_partition_npz(test_arrays, processed_dir / "test.npz")

    # Also compute global 24h feasibility count before partitioning for reporting
    global_24h = count_feasible_windows(
        cleaned_df["date_time"], window_length=seq_len, horizon=horizon
    )
    total_partitioned_windows = int(len(train_arrays.X) + len(val_arrays.X) + len(test_arrays.X))

    # Update split_manifest.json with actual window counts
    splits.manifest["partitions"]["train"]["window_count"] = int(len(train_arrays.X))
    splits.manifest["partitions"]["validation"]["window_count"] = int(len(val_arrays.X))
    splits.manifest["partitions"]["test"]["window_count"] = int(len(test_arrays.X))
    splits.manifest["total_window_count"] = total_partitioned_windows
    split_manifest_path.write_text(json.dumps(splits.manifest, indent=2), encoding="utf-8")

    # 5. Dataset & DataLoader runtime check (CPU + optional CUDA batch transfer)
    batch_size = int(cfg["training"]["batch_size"])
    device_cfg = str(cfg["training"]["device"])
    ds_train = TrafficGuardWindowDataset(
        train_npz, expected_sequence_length=seq_len, expected_num_features=7
    )
    ds_val = TrafficGuardWindowDataset(
        val_npz, expected_sequence_length=seq_len, expected_num_features=7
    )
    ds_test = TrafficGuardWindowDataset(
        test_npz, expected_sequence_length=seq_len, expected_num_features=7
    )

    dl_train = create_dataloader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=0, device=device_cfg
    )
    dl_val = create_dataloader(
        ds_val, batch_size=batch_size, shuffle=False, num_workers=0, device=device_cfg
    )
    dl_test = create_dataloader(
        ds_test, batch_size=batch_size, shuffle=False, num_workers=0, device=device_cfg
    )

    batch_x, batch_y = next(iter(dl_train))
    cuda_batch_transfer_ok = False
    if torch.cuda.is_available():
        bx_cuda = batch_x.to("cuda:0", non_blocking=True)
        by_cuda = batch_y.to("cuda:0", non_blocking=True)
        cuda_batch_transfer_ok = bx_cuda.device.type == "cuda" and by_cuda.device.type == "cuda"

    # 6. Visualizations
    figures_generated: dict[str, dict[str, str]] = {}
    if generate_plots:
        figures_generated = generate_preprocessing_figures(
            cleaned_df=cleaned_df,
            train_df=splits.train,
            val_df=splits.validation,
            test_df=splits.test,
            train_arrays=train_arrays,
            cleaning_report=cleaning_report,
            total_24h_before_partition=global_24h["valid_samples"],
            total_24h_partitioned=total_partitioned_windows,
            output_dir=figures_dir,
        )

    # 7. Output checksums, deterministic scientific fingerprint, and manifest
    source_sha_after = compute_sha256(raw_path)
    if source_sha_before != source_sha_after:
        raise AssertionError("Raw dataset checksum changed during preprocessing!")

    output_files = {
        "interim_cleaned_csv": cleaned_csv_path,
        "split_manifest": split_manifest_path,
        "scaler": scaler_path,
        "historical_profiles": profiles_path,
        "train_npz": train_npz,
        "validation_npz": val_npz,
        "test_npz": test_npz,
    }
    output_metadata = {
        key: {
            "path": str(path.relative_to(project_root)).replace("\\", "/"),
            "size_bytes": int(path.stat().st_size),
            "sha256": compute_sha256(path),
        }
        for key, path in output_files.items()
    }

    scientific_core = {
        "source_dataset_sha256": source_sha_before,
        "sequence_length": seq_len,
        "forecast_horizon": horizon,
        "feature_order": list(feature_order),
        "split_ratios": split_cfg,
        "cleaning_report": cleaning_report,
        "split_manifest": splits.manifest,
        "scaler": scaler.to_dict(),
        "output_sha256": {k: v["sha256"] for k, v in output_metadata.items()},
    }
    scientific_fingerprint = _compute_scientific_fingerprint(scientific_core)

    manifest_path = processed_dir / "preprocessing_manifest.json"
    stale_previous_detected = False
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if prev.get("scientific_fingerprint_sha256") != scientific_fingerprint:
                stale_previous_detected = True
                logger.info(
                    "Detected stale preprocessing manifest; replaced with rebuilt artifacts."
                )
        except (json.JSONDecodeError, OSError):
            stale_previous_detected = True

    array_summary = {
        name: {
            "X_shape": list(arr.X.shape),
            "y_shape": list(arr.y.shape),
            "y_raw_shape": list(arr.y_raw.shape),
            "traffic_raw_shape": list(arr.traffic_raw.shape),
            "X_dtype": str(arr.X.dtype),
            "y_dtype": str(arr.y.dtype),
            "timestamp_dtype": str(arr.target_timestamps.dtype),
        }
        for name, arr in (
            ("train", train_arrays),
            ("validation", val_arrays),
            ("test", test_arrays),
        )
    }

    manifest_payload: dict[str, Any] = {
        "phase": "D3",
        "scientific_fingerprint_sha256": scientific_fingerprint,
        "git_revision": _get_git_revision(project_root),
        "source_dataset": {
            "path": str(raw_path.relative_to(project_root)).replace("\\", "/"),
            "sha256": source_sha_before,
        },
        "preprocessing_config": {
            "sequence_length": seq_len,
            "forecast_horizon": horizon,
            "measurement_frequency": cfg["forecasting"]["measurement_frequency"],
            "feature_order": list(feature_order),
            "timestamp_policy": (
                "Naive local US Central Time preserved without UTC conversion or DST localization; "
                "nominal 1-hour grid continuity enforced."
            ),
            "cleaning_rules": [
                "preserve_literal_None_holiday",
                "remove_exact_duplicate_rows",
                "exclude_conflicting_traffic_targets",
                "retain_valid_zero_and_peak_traffic",
                "retain_valid_traffic_despite_unused_weather_anomalies",
                "no_synthetic_imputation_across_gaps",
            ],
        },
        "cleaning_report": cleaning_report,
        "split_manifest": splits.manifest,
        "global_24h_windows_before_partition": int(global_24h["valid_samples"]),
        "total_partitioned_24h_windows": total_partitioned_windows,
        "normalization": scaler.to_dict(),
        "arrays": array_summary,
        "outputs": output_metadata,
        "stale_previous_artifacts_replaced": stale_previous_detected,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    elapsed_sec = round(time.perf_counter() - t0, 4)
    rss_mb = round(psutil.Process().memory_info().rss / (1024**2), 2)

    summary_payload: dict[str, Any] = {
        "phase": "D3",
        "runtime_seconds": elapsed_sec,
        "process_rss_mb": rss_mb,
        "scientific_fingerprint_sha256": scientific_fingerprint,
        "source_dataset_sha256": source_sha_before,
        "cleaning_summary": {
            "raw_rows": cleaning_report["raw_row_count"],
            "exact_duplicates_removed": cleaning_report["exact_duplicate_rows_removed"],
            "conflicting_timestamps_excluded": cleaning_report[
                "conflicting_timestamp_groups_excluded"
            ],
            "final_unique_timestamps": cleaning_report["final_unique_timestamps"],
            "continuous_segments": cleaning_report["continuous_segment_count"],
            "holiday_hours": cleaning_report["holiday_hour_distribution"],
        },
        "scaler_summary": {
            "training_mean": scaler.training_mean,
            "training_std": scaler.training_std,
            "training_observation_count": scaler.training_observation_count,
        },
        "arrays": array_summary,
        "dataloader_verification": {
            "batch_size": batch_size,
            "train_batches": len(dl_train),
            "val_batches": len(dl_val),
            "test_batches": len(dl_test),
            "sample_batch_X_shape": list(batch_x.shape),
            "sample_batch_y_shape": list(batch_y.shape),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_batch_transfer_ok": cuda_batch_transfer_ok,
        },
        "outputs": output_metadata,
        "figures_generated": list(figures_generated.keys()),
    }
    if write_summary:
        (metrics_dir / "preprocessing_summary.json").write_text(
            json.dumps(summary_payload, indent=2), encoding="utf-8"
        )

    logger.info(
        "D3 preprocessing completed in %.2fs (fingerprint: %s)", elapsed_sec, scientific_fingerprint
    )
    return summary_payload


def main() -> int:
    """CLI entrypoint for TrafficGuard Phase D3 preprocessing."""
    parser = argparse.ArgumentParser(description="Prepare clean model-ready TrafficGuard datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating preprocessing figures.",
    )
    args = parser.parse_args()

    configure_logging()
    summary = run_preprocessing_pipeline(
        config_path=args.config,
        generate_plots=not args.no_plots,
    )
    print(f"Runtime: {summary['runtime_seconds']}s | RSS: {summary['process_rss_mb']} MB")
    print(f"Scientific fingerprint: {summary['scientific_fingerprint_sha256']}")
    print(
        f"Scaler (train only): mean={summary['scaler_summary']['training_mean']:.4f}, "
        f"std={summary['scaler_summary']['training_std']:.4f}"
    )
    for split_name, info in summary["arrays"].items():
        print(f"  {split_name}: X={info['X_shape']} ({info['X_dtype']}), y={info['y_shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
