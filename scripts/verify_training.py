"""D6 training verification, genuine-data pilot runs, baseline pilots, and plots."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from trafficguard.data.download import compute_sha256
from trafficguard.data.eda import _configure_plot_style, _save_figure
from trafficguard.evaluation.baselines import run_baseline_suite
from trafficguard.training.experiment import generate_experiment_registry
from trafficguard.training.trainer import train_single_experiment
from trafficguard.training.validation import SharedValidationProtocol
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path


def _verify_interruption_recovery(config_path: Path) -> dict[str, Any]:
    """Compare 2 uninterrupted epochs vs 1 epoch + resume 1 epoch in isolated temp dirs."""
    with tempfile.TemporaryDirectory(prefix="tg_resume_verify_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        unint_root = tmp_path / "uninterrupted"
        resum_root = tmp_path / "resumed"

        res_full = train_single_experiment(
            architecture="cnn_lstm",
            version="V4",
            seed=42,
            mode="pilot",
            config_path=config_path,
            config_overrides={"training": {"max_epochs": 2, "device": "cpu"}},
            checkpoints_root=unint_root,
            restart=True,
        )

        # Part 1: stop after 1 epoch (simulate interruption prior to epoch 2)
        _ = train_single_experiment(
            architecture="cnn_lstm",
            version="V4",
            seed=42,
            mode="pilot",
            config_path=config_path,
            config_overrides={"training": {"max_epochs": 1, "device": "cpu"}},
            checkpoints_root=resum_root,
            restart=True,
        )
        # Mark manifest interrupted so resume flow mimics an interrupted run
        mf_path = resum_root / "pilot" / "cnn_lstm" / "V4" / "seed_42" / "run_manifest.json"
        mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
        mf_data["status"] = "interrupted"
        mf_path.write_text(json.dumps(mf_data, indent=2), encoding="utf-8")

        res_resumed = train_single_experiment(
            architecture="cnn_lstm",
            version="V4",
            seed=42,
            mode="pilot",
            config_path=config_path,
            config_overrides={"training": {"max_epochs": 2, "device": "cpu"}},
            checkpoints_root=resum_root,
            resume=True,
        )

        h_full = res_full["history"]
        h_res = res_resumed["history"]
        p_full = [p.detach().cpu() for p in res_full["model"].parameters()]
        p_res = [p.detach().cpu() for p in res_resumed["model"].parameters()]

        bitwise_weights = all(torch.equal(a, b) for a, b in zip(p_full, p_res, strict=True))
        max_weight_diff = float(
            max(torch.max(torch.abs(a - b)).item() for a, b in zip(p_full, p_res, strict=True))
        )
        mae_diff = float(
            np.max(np.abs(h_full["val_mixed_mae"].to_numpy() - h_res["val_mixed_mae"].to_numpy()))
        )

        return {
            "device": "cpu",
            "epochs_compared": 2,
            "uninterrupted_epochs": len(h_full),
            "resumed_epochs": len(h_res),
            "epoch_progression_matches": h_full["epoch"].tolist() == h_res["epoch"].tolist(),
            "bitwise_identical_weights": bitwise_weights,
            "max_abs_weight_diff": max_weight_diff,
            "max_abs_val_mixed_mae_diff": mae_diff,
            "passed": (
                h_full["epoch"].tolist() == [0, 1]
                and h_res["epoch"].tolist() == [0, 1]
                and max_weight_diff < 1e-5
                and mae_diff < 1e-4
            ),
        }


def _verify_cpu_training_smoke(config_path: Path) -> dict[str, Any]:
    """Run a 1-epoch CPU smoke test in a temporary directory."""
    with tempfile.TemporaryDirectory(prefix="tg_cpu_smoke_") as tmp_dir:
        res = train_single_experiment(
            architecture="cnn",
            version="V4",
            seed=42,
            mode="pilot",
            config_path=config_path,
            config_overrides={"training": {"max_epochs": 1, "device": "cpu"}},
            checkpoints_root=Path(tmp_dir),
            restart=True,
        )
        m = res["manifest"]
        return {
            "device_resolved": m.device_resolved,
            "completed_epochs": m.completed_epochs,
            "best_val_mixed_mae": m.best_val_mixed_mae,
            "runtime_sec": m.total_runtime_sec,
            "passed": m.status == "completed" and m.completed_epochs == 1,
        }


def _generate_pilot_plots(
    pilot_histories: dict[str, pd.DataFrame],
    pilot_summaries: list[dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    """Generate the 5 required D6 engineering pilot visualizations."""
    _configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    colors = {
        "cnn_V4": "#08519c",
        "lstm_V4": "#238b45",
        "cnn_lstm_V4": "#d94801",
        "cnn_lstm_V1": "#6a51a3",
    }

    # 1. Training and validation normalized MSE loss curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for label, df in pilot_histories.items():
        epochs = df["epoch"] + 1
        col = colors.get(label, "#333333")
        axes[0].plot(epochs, df["train_normalized_mse"], marker="o", color=col, label=label)
        axes[1].plot(epochs, df["val_mixed_normalized_mse"], marker="s", color=col, label=label)
    axes[0].set_title("Training Loss (Normalized MSE)")
    axes[1].set_title("Mixed Validation Loss (Normalized MSE)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (normalized target units)")
        ax.set_xticks([1, 2])
        ax.legend(frameon=True, fontsize=8.5)
    fig.suptitle("D6 Engineering Pilot — Not Final Experimental Results", fontweight="bold", y=1.02)
    _save_figure(fig, figures_dir, "01_pilot_train_val_loss_curves")
    saved.append("01_pilot_train_val_loss_curves")

    # 2. Mixed validation MAE curves
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for label, df in pilot_histories.items():
        ax.plot(
            df["epoch"] + 1, df["val_mixed_mae"], marker="o", color=colors.get(label), label=label
        )
    ax.set_title(
        "Mixed Validation MAE Curves (D6 Engineering Pilot — Not Final Experimental Results)"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Mixed MAE (vehicles/hour)")
    ax.set_xticks([1, 2])
    ax.legend(frameon=True)
    _save_figure(fig, figures_dir, "02_pilot_mixed_val_mae_curves")
    saved.append("02_pilot_mixed_val_mae_curves")

    # 3. Clean validation MAE curves
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for label, df in pilot_histories.items():
        ax.plot(
            df["epoch"] + 1, df["val_clean_mae"], marker="s", color=colors.get(label), label=label
        )
    ax.set_title(
        "Clean Validation MAE Curves (D6 Engineering Pilot — Not Final Experimental Results)"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Clean MAE (vehicles/hour)")
    ax.set_xticks([1, 2])
    ax.legend(frameon=True)
    _save_figure(fig, figures_dir, "03_pilot_clean_val_mae_curves")
    saved.append("03_pilot_clean_val_mae_curves")

    # 4. Pilot epoch runtime comparison
    sum_df = pd.DataFrame(pilot_summaries)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(sum_df))
    w = 0.25
    ax.bar(x - w, sum_df["mean_aug_time_sec"], width=w, label="Augmentation", color="#6baed6")
    ax.bar(x, sum_df["mean_train_compute_sec"], width=w, label="Train Compute", color="#08519c")
    ax.bar(x + w, sum_df["mean_val_time_sec"], width=w, label="Validation", color="#fe9929")
    ax.set_xticks(x)
    ax.set_xticklabels(sum_df["label"], rotation=10)
    ax.set_ylabel("Mean Per-Epoch Time (seconds)")
    ax.set_title(
        "Pilot Per-Epoch Runtime Breakdown (D6 Engineering Pilot — Not Final Experimental Results)"
    )
    ax.legend(frameon=True)
    _save_figure(fig, figures_dir, "04_pilot_epoch_runtime_comparison")
    saved.append("04_pilot_epoch_runtime_comparison")

    # 5. Peak GPU memory comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    alloc_vals = [float(v or 0.0) for v in sum_df["max_cuda_allocated_mb"]]
    res_vals = [float(v or 0.0) for v in sum_df["max_cuda_reserved_mb"]]
    ax.bar(x - 0.18, alloc_vals, width=0.35, label="Peak Allocated (MB)", color="#31a354")
    ax.bar(
        x + 0.18,
        res_vals,
        width=0.35,
        label="Peak Reserved (MB)",
        color="#a1d99b",
        edgecolor="#333333",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sum_df["label"], rotation=10)
    ax.set_ylabel("GPU Memory (MB)")
    ax.set_title(
        "Pilot Peak CUDA Memory Usage (D6 Engineering Pilot — Not Final Experimental Results)"
    )
    ax.legend(frameon=True)
    _save_figure(fig, figures_dir, "05_pilot_peak_gpu_memory_comparison")
    saved.append("05_pilot_peak_gpu_memory_comparison")

    return saved


def run_d6_verification(config_path: Path = Path("configs/default.yaml")) -> dict[str, Any]:
    """Execute complete D6 verification, 4 neural pilots, baseline pilots, and plots."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    pilot_hist_dir = metrics_dir / "pilots"
    pilot_hist_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = resolve_project_path(cfg["paths"]["figures"]) / "training_pilots"
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])

    raw_sha = compute_sha256(raw_path)
    prep_fp = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )["scientific_fingerprint_sha256"]

    # 1. Shared validation protocol & parity checks
    val_proto = SharedValidationProtocol.from_config(config_path=config_path)
    val_manifest_path = metrics_dir / "validation_protocol_manifest.json"
    val_proto.save_manifest(val_manifest_path)

    v1_ds = val_proto.get_tensor_dataset("V1", "mixed")
    v4_ds = val_proto.get_tensor_dataset("V4", "mixed")
    val_first7_parity = bool(torch.equal(v1_ds.tensors[0], v4_ds.tensors[0][:, :, :7]))

    # 2. Full experiment registry (36 neural + 8 baseline definitions)
    registry = generate_experiment_registry(
        config_path=config_path,
        output_path=metrics_dir / "experiment_registry.json",
    )

    # 3. Interruption recovery & CPU training smoke verification
    resume_report = _verify_interruption_recovery(config_path)
    cpu_smoke = _verify_cpu_training_smoke(config_path)

    # 4. Execute the 4 genuine-data neural pilot runs (2 epochs each, seed 42, isolated pilot namespace)
    pilot_specs = [
        ("cnn", "V4", 42),
        ("lstm", "V4", 42),
        ("cnn_lstm", "V4", 42),
        ("cnn_lstm", "V1", 42),
    ]
    pilot_summaries: list[dict[str, Any]] = []
    pilot_histories: dict[str, pd.DataFrame] = {}

    for arch, ver, seed in pilot_specs:
        label = f"{arch}_{ver}"
        res = train_single_experiment(
            architecture=arch,
            version=ver,
            seed=seed,
            mode="pilot",
            config_path=config_path,
            config_overrides={"training": {"max_epochs": 2}},
            restart=True,
        )
        m = res["manifest"]
        hist_df = res["history"]
        hist_df.to_csv(pilot_hist_dir / f"{label}_seed{seed}_history.csv", index=False)
        pilot_histories[label] = hist_df

        pilot_summaries.append(
            {
                "label": label,
                "run_id": m.run_id,
                "architecture": arch,
                "version": ver,
                "seed": seed,
                "device_resolved": m.device_resolved,
                "completed_epochs": m.completed_epochs,
                "best_epoch": m.best_epoch,
                "best_val_mixed_mae": round(float(m.best_val_mixed_mae or 0.0), 4),
                "best_val_clean_mae": round(float(m.best_val_clean_mae or 0.0), 4),
                "final_train_mae": round(float(hist_df["train_mae"].iloc[-1]), 4),
                "dataset_prep_sec": res["dataset_prep_sec"],
                "mean_epoch_runtime_sec": round(float(hist_df["epoch_runtime_sec"].mean()), 4),
                "mean_aug_time_sec": round(float(hist_df["augmentation_time_sec"].mean()), 4),
                "mean_train_compute_sec": round(float(hist_df["train_compute_time_sec"].mean()), 4),
                "mean_val_time_sec": round(float(hist_df["validation_time_sec"].mean()), 4),
                "total_runtime_sec": m.total_runtime_sec,
                "max_cuda_allocated_mb": m.max_cuda_allocated_mb,
                "max_cuda_reserved_mb": m.max_cuda_reserved_mb,
            }
        )

    pd.DataFrame(pilot_summaries).to_csv(metrics_dir / "training_pilot_summary.csv", index=False)

    # 5. Bounded baseline pilots (Persistence, Seasonal, 30-tree Standard/Robust XGBoost)
    t_base_start = time.perf_counter()
    baseline_pilots = run_baseline_suite(
        baseline="all",
        seed=42,
        mode="pilot",
        n_estimators=30,
        config_path=config_path,
    )
    baseline_pilot_sec = round(time.perf_counter() - t_base_start, 3)

    # 6. Revised D7 runtime estimate using actual measured pilot epoch durations
    v4_pilots = {row["architecture"]: row for row in pilot_summaries if row["version"] == "V4"}
    v1_pilot = next(row for row in pilot_summaries if row["version"] == "V1")
    mean_v4_epoch_sec = float(
        np.mean([v4_pilots[a]["mean_epoch_runtime_sec"] for a in ("cnn", "lstm", "cnn_lstm")])
    )
    v1_epoch_sec = float(v1_pilot["mean_epoch_runtime_sec"])
    # 27 mixed-outage runs (V2/V3/V4) + 9 clean runs (V1); assuming 15 avg epochs (with early stopping) or 30 max
    est_36_max30_min = ((27 * mean_v4_epoch_sec + 9 * v1_epoch_sec) * 30.0) / 60.0
    est_36_early15_min = ((27 * mean_v4_epoch_sec + 9 * v1_epoch_sec) * 15.0) / 60.0

    pilot_benchmark = {
        "note": "D6 engineering pilot timings — not final experimental results; full runtime estimates are extrapolations.",
        "pilot_runs": pilot_summaries,
        "baseline_pilot_runtime_sec": baseline_pilot_sec,
        "revised_d7_estimates": {
            "measured_mean_v4_epoch_sec": round(mean_v4_epoch_sec, 4),
            "measured_v1_epoch_sec": round(v1_epoch_sec, 4),
            "neural_36_runs_max_30_epochs_minutes": round(est_36_max30_min, 2),
            "neural_36_runs_expected_15_epochs_early_stop_minutes": round(est_36_early15_min, 2),
            "assumptions": (
                "Includes per-epoch D4 augmentation, shared validation, and atomic checkpointing; "
                "excludes final 21-scenario test evaluation (~3-5 min estimated) and full 300-tree XGBoost fitting (~2-4 min)."
            ),
        },
    }
    (metrics_dir / "training_pilot_benchmark.json").write_text(
        json.dumps(pilot_benchmark, indent=2), encoding="utf-8"
    )

    # 7. Pilot visualizations
    figures_generated = _generate_pilot_plots(pilot_histories, pilot_summaries, figures_dir)

    verification_report = {
        "phase": "D6",
        "source_dataset_sha256": raw_sha,
        "preprocessing_fingerprint": prep_fp,
        "validation_protocol_fingerprint": val_proto.protocol_fingerprint,
        "validation_first7_parity_v1_v4": val_first7_parity,
        "interruption_recovery_verification": resume_report,
        "cpu_training_smoke": cpu_smoke,
        "baseline_pilots": baseline_pilots,
        "experiment_registry_counts": registry["counts"],
        "figures_generated": figures_generated,
        "all_checks_passed": bool(
            val_first7_parity and resume_report["passed"] and cpu_smoke["passed"]
        ),
    }
    (metrics_dir / "training_verification.json").write_text(
        json.dumps(verification_report, indent=2), encoding="utf-8"
    )
    return verification_report


def main() -> int:
    """CLI entrypoint for D6 training verification."""
    parser = argparse.ArgumentParser(description="Run D6 training verification and pilot runs.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    configure_logging()
    report = run_d6_verification(config_path=args.config)
    print(f"Validation first-7 parity: {report['validation_first7_parity_v1_v4']}")
    print(f"Interruption recovery passed: {report['interruption_recovery_verification']['passed']}")
    print(f"CPU training smoke passed: {report['cpu_training_smoke']['passed']}")
    print(f"ALL D6 VERIFICATION CHECKS PASSED: {report['all_checks_passed']}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
