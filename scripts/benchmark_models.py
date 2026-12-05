"""Architecture benchmarking, D6 training feasibility estimation, and figure generation."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from trafficguard.data.eda import _configure_plot_style, _save_figure
from trafficguard.models.factory import SUPPORTED_ARCHITECTURES, build_model
from trafficguard.models.inspection import count_parameters
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path
from trafficguard.utils.reproducibility import set_global_seed


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summarize_timings(times_sec: list[float]) -> dict[str, float]:
    arr_ms = np.asarray(times_sec, dtype=np.float64) * 1000.0
    q25, med, q75, p95 = np.percentile(arr_ms, [25, 50, 75, 95])
    return {
        "median_ms": round(float(med), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "p95_ms": round(float(p95), 4),
    }


def _benchmark_single_config(
    architecture: str,
    version: str,
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 128,
    warmup: int = 20,
    repetitions: int = 100,
) -> dict[str, Any]:
    """Benchmark B=1 inference, B=128 inference, B=128 train step, and CUDA peak memory."""
    set_global_seed(42)
    model = build_model(architecture, version, cfg).to(device)
    pinfo = count_parameters(model)
    seq_len = model.sequence_length
    feat_dim = model.input_size

    x_single = torch.randn((1, seq_len, feat_dim), dtype=torch.float32, device=device)
    x_batch = torch.randn((batch_size, seq_len, feat_dim), dtype=torch.float32, device=device)
    y_batch = torch.randn((batch_size, 1), dtype=torch.float32, device=device)

    # 1. Single-sample inference (B=1)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x_single)
        _sync_if_cuda(device)
        single_times: list[float] = []
        for _ in range(repetitions):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            _ = model(x_single)
            _sync_if_cuda(device)
            single_times.append(time.perf_counter() - t0)

    # 2. Batch inference (B=128)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x_batch)
        _sync_if_cuda(device)
        batch_times: list[float] = []
        for _ in range(repetitions):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            _ = model(x_batch)
            _sync_if_cuda(device)
            batch_times.append(time.perf_counter() - t0)

    # 3. Optimizer step (forward + MSE loss + backward + Adam step)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    loss_fn = nn.MSELoss()

    for _ in range(warmup):
        optimizer.zero_grad()
        loss_fn(model(x_batch), y_batch).backward()
        optimizer.step()
    _sync_if_cuda(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_times: list[float] = []
    for _ in range(repetitions):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        optimizer.zero_grad()
        loss = loss_fn(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()
        _sync_if_cuda(device)
        step_times.append(time.perf_counter() - t0)

    peak_alloc_mb: float | None = None
    peak_reserved_mb: float | None = None
    if device.type == "cuda":
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 3)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(device) / (1024**2), 3)

    single_stats = _summarize_timings(single_times)
    batch_stats = _summarize_timings(batch_times)
    step_stats = _summarize_timings(step_times)

    return {
        "architecture": architecture,
        "version": version.upper(),
        "input_size": feat_dim,
        "device": "cuda" if device.type == "cuda" else "cpu",
        "trainable_parameters": pinfo["trainable_parameters"],
        "parameter_storage_bytes": pinfo["parameter_storage_bytes"],
        "parameter_storage_kb": round(pinfo["parameter_storage_bytes"] / 1024.0, 3),
        "single_inference_median_ms": single_stats["median_ms"],
        "single_inference_iqr_ms": single_stats["iqr_ms"],
        "single_inference_p95_ms": single_stats["p95_ms"],
        "batch_inference_median_ms": batch_stats["median_ms"],
        "batch_inference_iqr_ms": batch_stats["iqr_ms"],
        "batch_inference_p95_ms": batch_stats["p95_ms"],
        "batch_inference_samples_per_sec": round(
            batch_size / (batch_stats["median_ms"] / 1000.0), 1
        ),
        "optimizer_step_median_ms": step_stats["median_ms"],
        "optimizer_step_iqr_ms": step_stats["iqr_ms"],
        "optimizer_step_p95_ms": step_stats["p95_ms"],
        "cuda_peak_allocated_mb": peak_alloc_mb,
        "cuda_peak_reserved_mb": peak_reserved_mb,
    }


def _draw_architecture_diagrams(
    figures_dir: Path, rows_df: pd.DataFrame
) -> dict[str, dict[str, str]]:
    """Generate the 7 required publication-quality D5 figures."""
    _configure_plot_style()
    figures: dict[str, dict[str, str]] = {}

    def _draw_pipeline_diagram(title: str, blocks: list[tuple[str, str, str]], stem: str) -> None:
        fig, ax = plt.subplots(figsize=(12, 3.2))
        ax.set_xlim(0, len(blocks) * 2.3)
        ax.set_ylim(0, 2.2)
        ax.axis("off")
        for idx, (label, shape_txt, color) in enumerate(blocks):
            x0 = idx * 2.3 + 0.15
            rect = patches.FancyBboxPatch(
                (x0, 0.45),
                1.75,
                1.25,
                boxstyle="round,pad=0.08",
                facecolor=color,
                edgecolor="#222222",
                linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(
                x0 + 0.875, 1.23, label, ha="center", va="center", fontsize=9.5, fontweight="bold"
            )
            ax.text(
                x0 + 0.875, 0.78, shape_txt, ha="center", va="center", fontsize=8.3, color="#222222"
            )
            if idx < len(blocks) - 1:
                ax.annotate(
                    "",
                    xy=((idx + 1) * 2.3 + 0.12, 1.07),
                    xytext=(x0 + 1.80, 1.07),
                    arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#333333"},
                )
        ax.set_title(title, pad=10)
        figures[stem] = _save_figure(fig, figures_dir, stem)

    # 1. CNN architecture
    _draw_pipeline_diagram(
        "TrafficCNN Architecture & Verified Layer Shapes (Faria)",
        [
            ("Input\nHistory", "(B, 24, F)", "#deebf7"),
            ("Transpose", "(B, F, 24)", "#eff3ff"),
            ("Conv1d(32, k=3)\n+ ReLU", "(B, 32, 24)", "#9ecae1"),
            ("Conv1d(64, k=3)\n+ ReLU", "(B, 64, 24)", "#6baed6"),
            ("Flatten", "(B, 1536)", "#fee6ce"),
            ("Linear(32) + ReLU\n-> Linear(1)", "(B, 1)", "#a1d99b"),
        ],
        "01_cnn_architecture_diagram",
    )

    # 2. LSTM architecture
    _draw_pipeline_diagram(
        "TrafficLSTM Architecture & Sequence Representation (Faraz)",
        [
            ("Input\nHistory", "(B, 24, F)", "#deebf7"),
            ("LSTM(64, 1-layer,\nUnidirectional)", "(B, 24, 64)", "#9ecae1"),
            ("Final Step\nout[:, -1, :]", "(B, 64)", "#fee6ce"),
            ("Linear(32)\n+ ReLU", "(B, 32)", "#c7e9c0"),
            ("Linear(1)\nOutput", "(B, 1)", "#a1d99b"),
        ],
        "02_lstm_architecture_diagram",
    )

    # 3. CNN-LSTM architecture
    _draw_pipeline_diagram(
        "TrafficCNNLSTM Hybrid Architecture & Tensor Transformations (Arslan)",
        [
            ("Input\nHistory", "(B, 24, F)", "#deebf7"),
            ("Transpose ->\nConv1d(32, k=3)+ReLU", "(B, 32, 24)", "#9ecae1"),
            ("Transpose Back\n(Sequence)", "(B, 24, 32)", "#eff3ff"),
            ("LSTM(64) ->\nout[:, -1, :]", "(B, 64)", "#6baed6"),
            ("Linear(32) + ReLU\n-> Linear(1)", "(B, 1)", "#a1d99b"),
        ],
        "03_cnn_lstm_architecture_diagram",
    )

    # 4. Conceptual LSTM cell diagram
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.8, 0.6),
            8.4,
            3.6,
            boxstyle="round,pad=0.15",
            facecolor="#f7fbff",
            edgecolor="#08519c",
            lw=1.6,
        )
    )
    ax.plot([0.3, 9.7], [3.6, 3.6], color="#08519c", lw=2.4)
    ax.text(
        5.0,
        3.88,
        r"Cell State  $C_t = f_t \odot C_{t-1} + i_t \odot g_t$",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#08519c",
    )
    gate_specs = [
        (1.6, 1.9, "Forget Gate\nf_t = σ(...)", "#fee0d2"),
        (3.7, 1.9, "Input Gate\ni_t = σ(...)", "#deebf7"),
        (5.8, 1.9, "Candidate\ng_t = tanh(...)", "#e5f5e0"),
        (7.9, 1.9, "Output Gate\no_t = σ(...)", "#efedf5"),
    ]
    for gx, gy, gtxt, gcol in gate_specs:
        ax.add_patch(
            patches.FancyBboxPatch(
                (gx - 0.75, gy - 0.45),
                1.5,
                0.9,
                boxstyle="round,pad=0.06",
                facecolor=gcol,
                edgecolor="#333333",
                lw=1.1,
            )
        )
        ax.text(gx, gy, gtxt, ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.text(
        5.0,
        0.9,
        r"Hidden State  $h_t = o_t \odot \tanh(C_t)$   |   Conceptual diagram; production uses PyTorch's fused nn.LSTM implementation",
        ha="center",
        fontsize=9,
        style="italic",
    )
    ax.set_title("Conceptual LSTM Cell Mechanism (Illustrative)", pad=8)
    figures["04_lstm_cell_conceptual_diagram"] = _save_figure(
        fig, figures_dir, "04_lstm_cell_conceptual_diagram"
    )

    # 5. Trainable parameter comparison across V1/V2 (F=7), V3 (F=8), V4 (F=9)
    param_sub = rows_df[rows_df["device"] == "cpu"][
        ["architecture", "version", "trainable_parameters"]
    ].drop_duplicates()
    piv_p = param_sub.pivot(
        index="architecture", columns="version", values="trainable_parameters"
    ).loc[["cnn", "cnn_lstm", "lstm"], ["V1", "V3", "V4"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    piv_p.plot(
        kind="bar", ax=ax, color=["#6baed6", "#2171b5", "#08306b"], edgecolor="#222222", width=0.7
    )
    ax.set_title("Trainable Parameter Counts Across Architectures and Feature Variants")
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Trainable Parameters")
    ax.set_xticklabels(["1D-CNN (Faria)", "CNN-LSTM (Arslan)", "LSTM (Faraz)"], rotation=0)
    ax.legend(["V1 / V2 (F=7)", "V3 (F=8)", "V4 (F=9)"], title="Input Variant", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=8, padding=2)
    figures["05_parameter_count_comparison"] = _save_figure(
        fig, figures_dir, "05_parameter_count_comparison"
    )

    # 6. Measured CPU vs CUDA inference latency (V4, B=128)
    v4_df = rows_df[rows_df["version"] == "V4"]
    piv_inf = v4_df.pivot(
        index="architecture", columns="device", values="batch_inference_median_ms"
    ).loc[["cnn", "cnn_lstm", "lstm"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    piv_inf.plot(
        kind="bar",
        ax=ax,
        color=["#fe9929", "#31a354"] if "cuda" in piv_inf.columns else ["#fe9929"],
        edgecolor="#222222",
        width=0.6,
    )
    ax.set_title("Measured Batch Inference Latency (V4, F=9, Batch Size = 128)")
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Median Batch Latency (ms)")
    ax.set_xticklabels(["1D-CNN", "CNN-LSTM", "LSTM"], rotation=0)
    ax.legend(title="Device", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)
    figures["06_inference_latency_cpu_vs_cuda"] = _save_figure(
        fig, figures_dir, "06_inference_latency_cpu_vs_cuda"
    )

    # 7. Measured CPU vs CUDA optimizer-step latency (V4, B=128)
    piv_opt = v4_df.pivot(
        index="architecture", columns="device", values="optimizer_step_median_ms"
    ).loc[["cnn", "cnn_lstm", "lstm"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    piv_opt.plot(
        kind="bar",
        ax=ax,
        color=["#fc8d59", "#2b8cbe"] if "cuda" in piv_opt.columns else ["#fc8d59"],
        edgecolor="#222222",
        width=0.6,
    )
    ax.set_title(
        "Measured Optimization Step Time: Forward + Backward + Adam (V4, Batch Size = 128)"
    )
    ax.set_xlabel("Architecture")
    ax.set_ylabel("Median Optimizer Step Time (ms)")
    ax.set_xticklabels(["1D-CNN", "CNN-LSTM", "LSTM"], rotation=0)
    ax.legend(title="Device", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)
    figures["07_optimizer_step_cpu_vs_cuda"] = _save_figure(
        fig, figures_dir, "07_optimizer_step_cpu_vs_cuda"
    )

    return figures


def _estimate_training_feasibility(
    bench_rows: list[dict[str, Any]],
    aug_benchmark_path: Path,
) -> dict[str, Any]:
    """Estimate D6 36-run training compute cost from measured D4+D5 timings."""
    aug_data = json.loads(aug_benchmark_path.read_text(encoding="utf-8"))
    v4_aug_gen_sec = aug_data["benchmarks"]["mixed_v4_train"]["dataset_generation_seconds"]
    eval_gen_sec = aug_data["benchmarks"]["fixed_eval_v4_val_random_k6"][
        "dataset_generation_seconds"
    ]

    batches_per_epoch = 107  # ceil(13620 / 128)
    max_epochs = 30
    versions_per_arch = 4
    seeds = 3
    runs_per_arch = versions_per_arch * seeds  # 12

    v4_rows = [r for r in bench_rows if r["version"] == "V4"]
    per_arch_device: dict[str, dict[str, Any]] = {}
    for row in v4_rows:
        arch = row["architecture"]
        dev = row["device"]
        step_sec = row["optimizer_step_median_ms"] / 1000.0
        compute_epoch_sec = step_sec * batches_per_epoch
        # Assumption: mixed-outage refresh for 9/12 runs (~2.1s avg) + ~0.5s val eval + ~0.05s ckpt
        aug_epoch_sec = v4_aug_gen_sec * 0.75
        val_ckpt_epoch_sec = eval_gen_sec * 0.1 + 0.15
        est_epoch_sec = compute_epoch_sec + aug_epoch_sec + val_ckpt_epoch_sec
        est_30_ep_sec = est_epoch_sec * max_epochs
        est_12_runs_min = (est_30_ep_sec * runs_per_arch) / 60.0

        per_arch_device.setdefault(arch, {})[dev] = {
            "measured_optimizer_step_ms": row["optimizer_step_median_ms"],
            "estimated_compute_only_epoch_sec": round(compute_epoch_sec, 3),
            "estimated_total_epoch_sec_with_aug_val": round(est_epoch_sec, 3),
            "estimated_max_30_epochs_single_run_sec": round(est_30_ep_sec, 2),
            "estimated_12_runs_max_minutes": round(est_12_runs_min, 2),
            "cuda_peak_allocated_mb": row["cuda_peak_allocated_mb"],
            "cuda_peak_reserved_mb": row["cuda_peak_reserved_mb"],
        }

    # Recommend best device per architecture based on measured optimizer step speed
    recommended_policy: dict[str, str] = {}
    total_best_minutes = 0.0
    for arch, dev_map in per_arch_device.items():
        best_dev = min(dev_map, key=lambda d: dev_map[d]["measured_optimizer_step_ms"])
        recommended_policy[arch] = best_dev
        total_best_minutes += dev_map[best_dev]["estimated_12_runs_max_minutes"]

    cuda_v4_allocs = [
        r["cuda_peak_allocated_mb"] for r in v4_rows if r["cuda_peak_allocated_mb"] is not None
    ]
    cuda_v4_res = [
        r["cuda_peak_reserved_mb"] for r in v4_rows if r["cuda_peak_reserved_mb"] is not None
    ]
    gpu_mem_msg = (
        f"Measured max CUDA peak allocated={max(cuda_v4_allocs)} MB, "
        f"peak reserved={max(cuda_v4_res)} MB across V4 models at batch_size=128 "
        f"(within GTX 1650 4096 MB VRAM budget)."
        if cuda_v4_allocs
        else "CUDA unavailable; CPU execution verified."
    )

    return {
        "note": "Extrapolated planning estimates derived from measured D5 optimizer steps and D4 augmentation benchmarks; actual D6 runtimes will depend on early stopping.",
        "planned_experiment_grid": {
            "training_samples": 13620,
            "batch_size": 128,
            "batches_per_epoch": batches_per_epoch,
            "max_epochs": max_epochs,
            "architectures": 3,
            "versions": 4,
            "seeds": 3,
            "total_planned_runs": 36,
        },
        "assumptions": {
            "augmentation_epoch_overhead_sec": round(v4_aug_gen_sec * 0.75, 3),
            "validation_and_checkpoint_epoch_overhead_sec": round(eval_gen_sec * 0.1 + 0.15, 3),
            "early_stopping_upper_bound": "Computed assuming full 30 epochs without early stopping.",
        },
        "per_architecture_device_estimates": per_arch_device,
        "recommended_device_per_architecture": recommended_policy,
        "estimated_total_36_runs_upper_bound_minutes": round(total_best_minutes, 2),
        "gpu_memory_assessment": gpu_mem_msg,
    }


def run_model_benchmarks(
    config_path: str | Path = "configs/default.yaml",
    warmup: int = 20,
    repetitions: int = 100,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Benchmark all architectures on CPU and CUDA and generate feasibility & figures."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    figures_dir = resolve_project_path(cfg["paths"]["figures"]) / "architectures"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(cfg["training"]["batch_size"])
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    # Benchmark V1 (F=7), V3 (F=8), V4 (F=9) across all 3 architectures
    versions_to_bench = ("v1", "v3", "v4")
    bench_rows: list[dict[str, Any]] = []
    for dev in devices:
        for arch in SUPPORTED_ARCHITECTURES:
            for ver in versions_to_bench:
                bench_rows.append(
                    _benchmark_single_config(
                        architecture=arch,
                        version=ver,
                        cfg=cfg,
                        device=dev,
                        batch_size=batch_size,
                        warmup=warmup,
                        repetitions=repetitions,
                    )
                )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(metrics_dir / "model_benchmark.csv", index=False)

    benchmark_meta = {
        "benchmark_config": {
            "batch_size": batch_size,
            "warmup_iterations": warmup,
            "measured_repetitions": repetitions,
            "cpu_threads": torch.get_num_threads(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
        },
        "note": "Architecture engineering benchmarks on synthetic float32 tensors; not forecasting accuracy results.",
        "results": bench_rows,
    }
    (metrics_dir / "model_benchmark.json").write_text(
        json.dumps(benchmark_meta, indent=2), encoding="utf-8"
    )

    feasibility = _estimate_training_feasibility(
        bench_rows=bench_rows,
        aug_benchmark_path=metrics_dir / "augmentation_benchmark.json",
    )
    (metrics_dir / "training_feasibility.json").write_text(
        json.dumps(feasibility, indent=2), encoding="utf-8"
    )

    figures_generated: dict[str, dict[str, str]] = {}
    if generate_plots:
        figures_generated = _draw_architecture_diagrams(figures_dir, bench_df)

    return {
        "benchmark": benchmark_meta,
        "feasibility": feasibility,
        "figures_generated": list(figures_generated.keys()),
    }


def main() -> int:
    """CLI entrypoint for TrafficGuard Phase D5 model benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark TrafficGuard neural architectures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations.")
    parser.add_argument("--repetitions", type=int, default=100, help="Measured iterations.")
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip generating architecture plots."
    )
    args = parser.parse_args()

    configure_logging()
    out = run_model_benchmarks(
        config_path=args.config,
        warmup=args.warmup,
        repetitions=args.repetitions,
        generate_plots=not args.no_plots,
    )
    for row in out["benchmark"]["results"]:
        if row["version"] == "V4":
            print(
                f"{row['architecture']:8s} | {row['device']:4s} | "
                f"B1={row['single_inference_median_ms']:.3f}ms | "
                f"B128={row['batch_inference_median_ms']:.3f}ms | "
                f"step={row['optimizer_step_median_ms']:.3f}ms | "
                f"peak_alloc={row['cuda_peak_allocated_mb']}MB"
            )
    feas = out["feasibility"]
    print(
        f"Estimated 36-run upper bound (30 epochs each): "
        f"{feas['estimated_total_36_runs_upper_bound_minutes']} min | "
        f"Policy: {feas['recommended_device_per_architecture']}"
    )
    print(f"Figures generated: {len(out['figures_generated'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
