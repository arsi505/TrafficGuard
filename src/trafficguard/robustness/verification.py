"""Verification, fairness checks, performance benchmarking, and D4 visualizations."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.download import compute_sha256
from trafficguard.data.eda import _configure_plot_style, _save_figure
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.patterns import (
    PRINCIPAL_OUTAGE_PATTERNS,
    SUPPORTED_MISSING_COUNTS,
    derive_rng,
    generate_outage_mask,
)
from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    build_evaluation_scenario_manifest,
    get_scenario,
)
from trafficguard.utils.config import load_config, resolve_project_path

logger = logging.getLogger(__name__)


def verify_empirical_training_distribution(
    train_ds_v2: TrafficGuardRobustDataset,
) -> dict[str, Any]:
    """Measure actual empirical clean/pattern/severity frequencies for one training epoch."""
    n = len(train_ds_v2)
    sids = train_ds_v2.scenario_ids
    counts = Counter(sids)
    clean_count = counts.get("clean", 0)
    corrupted_count = n - clean_count

    pattern_counts: dict[str, int] = dict.fromkeys(PRINCIPAL_OUTAGE_PATTERNS, 0)
    severity_counts: dict[int, int] = dict.fromkeys(SUPPORTED_MISSING_COUNTS, 0)
    held_out_count = 0

    for sid, cnt in counts.items():
        sc = get_scenario(sid)
        if sc.is_held_out:
            held_out_count += cnt
        if sc.pattern in pattern_counts:
            pattern_counts[sc.pattern] += cnt
        if sc.missing_count in severity_counts:
            severity_counts[sc.missing_count] += cnt

    return {
        "sample_count": n,
        "experiment_seed": train_ds_v2.experiment_seed,
        "epoch": train_ds_v2.epoch,
        "expected_clean_probability": train_ds_v2.clean_probability,
        "observed_clean_count": clean_count,
        "observed_clean_proportion": round(clean_count / n, 6),
        "observed_corrupted_count": corrupted_count,
        "observed_corrupted_proportion": round(corrupted_count / n, 6),
        "held_out_selected_count": held_out_count,
        "pattern_counts": pattern_counts,
        "pattern_proportions_within_corrupted": {
            p: round(c / corrupted_count, 6) for p, c in pattern_counts.items()
        },
        "severity_counts": {str(k): v for k, v in severity_counts.items()},
        "severity_proportions_within_corrupted": {
            str(k): round(c / corrupted_count, 6) for k, c in severity_counts.items()
        },
        "scenario_counts": dict(sorted(counts.items())),
    }


def verify_cross_version_and_fairness(
    base_datasets: dict[str, TrafficGuardWindowDataset],
    scaler: TrafficVolumeScaler,
    fallback_lookup: HistoricalFallbackLookup,
    experiment_seed: int = 42,
    eval_seed: int = 2026,
) -> dict[str, Any]:
    """Verify cross-version corruption parity, clean equivalence, and evaluation reproducibility."""
    train_base = base_datasets["train"]
    val_base = base_datasets["validation"]

    # 1. Clean V1 equivalence with D3 prepared X
    v1_clean = TrafficGuardRobustDataset(
        train_base, "train", "V1", "train", scaler, fallback_lookup, experiment_seed, eval_seed
    )
    v1_max_diff = float(torch.max(torch.abs(v1_clean._X_tensor - train_base.X)).item())

    # 2. V2, V3, V4 training parity on identical (seed, epoch)
    v2_tr = TrafficGuardRobustDataset(
        train_base,
        "train",
        "V2",
        "train",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        epoch=0,
    )
    v3_tr = TrafficGuardRobustDataset(
        train_base,
        "train",
        "V3",
        "train",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        epoch=0,
    )
    v4_tr = TrafficGuardRobustDataset(
        train_base,
        "train",
        "V4",
        "train",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        epoch=0,
    )

    v2_v3_first7_eq = bool(torch.equal(v2_tr._X_tensor, v3_tr._X_tensor[:, :, :7]))
    v2_v4_first7_eq = bool(torch.equal(v2_tr._X_tensor, v4_tr._X_tensor[:, :, :7]))
    v3_v4_mask_eq = bool(torch.equal(v3_tr._X_tensor[:, :, 7], v4_tr._X_tensor[:, :, 7]))
    masks_identical = bool(
        np.array_equal(v2_tr.observation_masks, v3_tr.observation_masks)
        and np.array_equal(v2_tr.observation_masks, v4_tr.observation_masks)
    )
    targets_identical = bool(torch.equal(v1_clean.y, v4_tr.y))

    # 3. Epoch-dependent variation in training
    v4_tr_e1 = TrafficGuardRobustDataset(
        train_base,
        "train",
        "V4",
        "train",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        epoch=0,
    )
    v4_tr_e1.set_epoch(1)
    epoch_masks_differ = not np.array_equal(v4_tr.observation_masks, v4_tr_e1.observation_masks)

    # 4. Evaluation reproducibility & V1-V4 parity on fixed scenario
    eval_a = TrafficGuardRobustDataset(
        val_base,
        "validation",
        "V1",
        "eval",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        scenario_id="random_k6",
    )
    eval_b = TrafficGuardRobustDataset(
        val_base,
        "validation",
        "V4",
        "eval",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        scenario_id="random_k6",
    )
    eval_masks_match = bool(np.array_equal(eval_a.observation_masks, eval_b.observation_masks))
    eval_first7_match = bool(torch.equal(eval_a._X_tensor, eval_b._X_tensor[:, :, :7]))

    # 5. Clean V3 & V4 check (mask all 1s, staleness all 0s)
    v4_clean_eval = TrafficGuardRobustDataset(
        val_base,
        "validation",
        "V4",
        "eval",
        scaler,
        fallback_lookup,
        experiment_seed,
        eval_seed,
        scenario_id="clean",
    )
    clean_mask_all_ones = bool(torch.all(v4_clean_eval._X_tensor[:, :, 7] == 1.0).item())
    clean_stale_all_zeros = bool(torch.all(v4_clean_eval._X_tensor[:, :, 8] == 0.0).item())

    return {
        "v1_clean_vs_d3_max_abs_diff": v1_max_diff,
        "v2_v3_first7_exact_match": v2_v3_first7_eq,
        "v2_v4_first7_exact_match": v2_v4_first7_eq,
        "v3_v4_mask_exact_match": v3_v4_mask_eq,
        "v2_v3_v4_masks_identical": masks_identical,
        "targets_identical_across_versions": targets_identical,
        "training_masks_vary_across_epochs": epoch_masks_differ,
        "eval_masks_identical_v1_vs_v4": eval_masks_match,
        "eval_first7_identical_v1_vs_v4": eval_first7_match,
        "clean_v4_mask_all_ones": clean_mask_all_ones,
        "clean_v4_staleness_all_zeros": clean_stale_all_zeros,
        "all_checks_passed": all(
            [
                v1_max_diff < 1e-6,
                v2_v3_first7_eq,
                v2_v4_first7_eq,
                v3_v4_mask_eq,
                masks_identical,
                targets_identical,
                epoch_masks_differ,
                eval_masks_match,
                eval_first7_match,
                clean_mask_all_ones,
                clean_stale_all_zeros,
            ]
        ),
    }


def benchmark_augmentation_and_loaders(
    base_datasets: dict[str, TrafficGuardWindowDataset],
    scaler: TrafficVolumeScaler,
    fallback_lookup: HistoricalFallbackLookup,
    batch_size: int = 128,
    device: str = "auto",
) -> dict[str, Any]:
    """Benchmark sample-generation, full-epoch DataLoader throughput, and memory usage."""
    proc = psutil.Process()
    benchmarks: dict[str, Any] = {}
    cases = [
        ("clean_v1_train", "train", "V1", "train", "clean", True),
        ("mixed_v2_train", "train", "V2", "train", "clean", True),
        ("mixed_v3_train", "train", "V3", "train", "clean", True),
        ("mixed_v4_train", "train", "V4", "train", "clean", True),
        ("fixed_eval_v4_val_random_k6", "validation", "V4", "eval", "random_k6", False),
    ]

    for label, split, version, mode, sid, shuffle in cases:
        base_ds = base_datasets[split]
        t_gen_start = time.perf_counter()
        ds = TrafficGuardRobustDataset(
            base_dataset=base_ds,
            split=split,
            version=version,
            mode=mode,
            scaler=scaler,
            fallback_lookup=fallback_lookup,
            scenario_id=sid,
        )
        gen_time = time.perf_counter() - t_gen_start

        loader = create_robust_dataloader(
            ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, device=device
        )
        t_batch_start = time.perf_counter()
        batch_count = 0
        sample_count = 0
        first_batch_shape: list[int] = []
        for bx, _by in loader:
            if batch_count == 0:
                first_batch_shape = list(bx.shape)
            batch_count += 1
            sample_count += int(bx.shape[0])
        batch_time = time.perf_counter() - t_batch_start

        total_time = gen_time + batch_time
        benchmarks[label] = {
            "split": split,
            "version": version,
            "mode": mode,
            "sample_count": sample_count,
            "batch_count": batch_count,
            "first_batch_shape": first_batch_shape,
            "dataset_generation_seconds": round(gen_time, 5),
            "dataloader_iteration_seconds": round(batch_time, 5),
            "total_epoch_seconds": round(total_time, 5),
            "samples_per_second_iteration": round(sample_count / max(batch_time, 1e-6), 1),
            "samples_per_second_end_to_end": round(sample_count / max(total_time, 1e-6), 1),
        }

    # CUDA single-batch transfer check
    cuda_ok = False
    if torch.cuda.is_available():
        v4_ds = TrafficGuardRobustDataset(
            base_datasets["train"], "train", "V4", "train", scaler, fallback_lookup
        )
        v4_loader = create_robust_dataloader(
            v4_ds, batch_size=batch_size, shuffle=True, device=device
        )
        bx, by = next(iter(v4_loader))
        bx_gpu = bx.to("cuda:0", non_blocking=True)
        by_gpu = by.to("cuda:0", non_blocking=True)
        cuda_ok = bx_gpu.device.type == "cuda" and by_gpu.device.type == "cuda"

    return {
        "batch_size": batch_size,
        "num_workers": 0,
        "process_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_batch_transfer_ok": cuda_ok,
        "benchmarks": benchmarks,
    }


def generate_robustness_visualizations(
    train_base: TrafficGuardWindowDataset,
    scaler: TrafficVolumeScaler,
    fallback_lookup: HistoricalFallbackLookup,
    emp_dist: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, dict[str, str]]:
    """Generate the 9 required publication-quality D4 robustness figures from genuine data."""
    _configure_plot_style()
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = fig_dir / "data"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Select a genuine daytime/varied training window (sample 100) for clear visual inspection
    sample_idx = 100
    clean_raw = train_base.traffic_raw[sample_idx].copy()
    cal_feats = train_base.X[sample_idx, :, 1:].numpy().copy()
    start_ts = pd.Timestamp(train_base.window_start_timestamps[sample_idx])
    target_ts = pd.Timestamp(train_base.target_timestamps[sample_idx])
    hist_ts = pd.date_range(start=start_ts, periods=24, freq="1h")
    hours_rel = np.arange(-24, 0)
    fallback_vals = np.array(
        [fallback_lookup.lookup(int(t.day_of_week), int(t.hour)) for t in hist_ts],
        dtype=np.float32,
    )

    from trafficguard.robustness.imputation import (
        causal_impute_with_precomputed_fallback,
        corrupt_traffic_sequence,
    )
    from trafficguard.robustness.reliability_features import compute_staleness

    generated: dict[str, dict[str, str]] = {}

    # 1. Comparison of clean, early, middle, recent, and random missingness (k=6)
    patterns_demo = ["clean", "early", "middle", "recent", "random"]
    mask_matrix = np.vstack(
        [
            generate_outage_mask(
                p,
                0 if p == "clean" else 6,
                24,
                derive_rng("viz", p, 6, sample_idx),
            )
            for p in patterns_demo
        ]
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.imshow(mask_matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(len(patterns_demo)))
    ax.set_yticklabels(
        ["Clean (k=0)", "Early (k=6)", "Middle (k=6)", "Recent (k=6)", "Random (k=6)"]
    )
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h}" for h in hours_rel], fontsize=8.5)
    ax.set_xlabel("Historical Hour Offset from Target t (hours)")
    ax.set_title(
        f"Comparison of Outage Patterns (L=24h, Sample {sample_idx} starting {start_ts:%Y-%m-%d %H:%M}; Green=1, Red=0)"
    )
    generated["01_outage_patterns_comparison"] = _save_figure(
        fig, fig_dir, "01_outage_patterns_comparison"
    )

    # 2. Comparison of all four missingness severities (recent outage k=3,6,9,12)
    sevs = [3, 6, 9, 12]
    sev_matrix = np.vstack([generate_outage_mask("recent", k, 24) for k in sevs])
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.imshow(sev_matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(len(sevs)))
    ax.set_yticklabels([f"Recent Outage k={k}h ({k / 24 * 100:.1f}%)" for k in sevs])
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h}" for h in hours_rel], fontsize=8.5)
    ax.set_xlabel("Historical Hour Offset from Target t (hours)")
    ax.set_title("Comparison of Missingness Severities (k = 3, 6, 9, 12 Hours)")
    generated["02_missingness_severities_comparison"] = _save_figure(
        fig, fig_dir, "02_missingness_severities_comparison"
    )

    # Helper masks for Figures 3-6 (Middle k=6 on genuine training window)
    mid_mask = generate_outage_mask("middle", 6, 24)
    mid_corr = corrupt_traffic_sequence(clean_raw, mid_mask)
    mid_imp = causal_impute_with_precomputed_fallback(mid_corr, mid_mask, fallback_vals)
    mid_raw_stale, mid_norm_stale = compute_staleness(mid_mask, 24)

    # 3. Original versus artificially corrupted traffic
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(
        hours_rel,
        clean_raw,
        color="#999999",
        linestyle="--",
        linewidth=1.4,
        label="Original Hidden Traffic (Eval Reference)",
    )
    obs_idx = mid_mask == 1
    miss_idx = mid_mask == 0
    ax.plot(
        hours_rel[obs_idx],
        mid_corr[obs_idx],
        "o",
        color="#08519c",
        markersize=6,
        label="Available Observations (Mask = 1)",
    )
    ax.scatter(
        hours_rel[miss_idx],
        clean_raw[miss_idx],
        marker="x",
        s=70,
        color="#de2d26",
        zorder=5,
        label="Withheld Outage Slots (Mask = 0, Hidden)",
    )
    ax.set_xticks(hours_rel[::2])
    ax.set_title(
        f"Original vs. Artificially Corrupted Traffic (Middle Outage k=6h, Sample {sample_idx})"
    )
    ax.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    generated["03_original_vs_corrupted_traffic"] = _save_figure(
        fig, fig_dir, "03_original_vs_corrupted_traffic"
    )

    # 4. Original versus causally imputed traffic
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(
        hours_rel,
        clean_raw,
        color="#999999",
        linestyle="--",
        linewidth=1.4,
        label="Original Traffic (Hidden During Outage)",
    )
    ax.plot(
        hours_rel,
        mid_imp,
        marker="o",
        markersize=4.5,
        color="#2b8cbe",
        linewidth=1.8,
        label="Causally Imputed Input Sequence (Forward-Fill)",
    )
    ax.scatter(
        hours_rel[miss_idx],
        mid_imp[miss_idx],
        color="#fe9929",
        s=65,
        zorder=5,
        edgecolor="#222222",
        label="Forward-Filled Imputed Values",
    )
    ax.set_xticks(hours_rel[::2])
    ax.set_title(
        f"Original vs. Causally Imputed Traffic (Middle Outage k=6h, Target {target_ts:%Y-%m-%d %H:%M})"
    )
    ax.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    generated["04_original_vs_imputed_traffic"] = _save_figure(
        fig, fig_dir, "04_original_vs_imputed_traffic"
    )

    # 5. Observation-mask visualization
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.step(hours_rel, mid_mask, where="mid", color="#08519c", linewidth=2.2)
    ax.fill_between(hours_rel, 0, mid_mask, step="mid", color="#9ecae1", alpha=0.5)
    ax.set_ylim(-0.1, 1.2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0 (Missing)", "1 (Available)"])
    ax.set_xticks(hours_rel[::2])
    ax.set_title("Binary Observation Mask Channel (Middle Outage k=6h)")
    ax.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax.set_ylabel("Mask Value")
    generated["05_observation_mask_visualization"] = _save_figure(
        fig, fig_dir, "05_observation_mask_visualization"
    )

    # 6. Raw and normalized staleness visualization
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(
        hours_rel,
        mid_raw_stale,
        color="#fc8d59",
        alpha=0.85,
        edgecolor="#333333",
        label="Raw Staleness (hours)",
    )
    ax1.set_ylabel("Raw Staleness (elapsed missing hours)")
    ax1.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax1.set_xticks(hours_rel[::2])
    ax2 = ax1.twinx()
    ax2.plot(
        hours_rel,
        mid_norm_stale,
        marker="s",
        markersize=4,
        color="#08519c",
        linewidth=1.8,
        label="Normalized Staleness (raw / 24)",
    )
    ax2.set_ylabel("Normalized Staleness [0, 1]")
    ax1.set_title("Raw vs. Normalized Staleness Feature (Middle Outage k=6h)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    generated["06_staleness_visualization"] = _save_figure(
        fig, fig_dir, "06_staleness_visualization"
    )

    # 7. Leading-outage seasonal fallback example (Early outage k=6)
    early_mask = generate_outage_mask("early", 6, 24)
    early_corr = corrupt_traffic_sequence(clean_raw, early_mask)
    early_imp = causal_impute_with_precomputed_fallback(early_corr, early_mask, fallback_vals)
    early_stale, _ = compute_staleness(early_mask, 24)
    early_miss = early_mask == 0

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(
        hours_rel,
        clean_raw,
        color="#999999",
        linestyle="--",
        linewidth=1.4,
        label="Original Traffic (Hidden at Leading Outage)",
    )
    ax.plot(
        hours_rel,
        early_imp,
        marker="o",
        markersize=4.5,
        color="#238b45",
        linewidth=1.8,
        label="Imputed Input (Leading Seasonal Fallback + Observed)",
    )
    ax.scatter(
        hours_rel[early_miss],
        early_imp[early_miss],
        color="#d95f0e",
        s=70,
        zorder=5,
        edgecolor="#222222",
        label="Training-Derived Weekday+Hour Fallback",
    )
    ax.set_xticks(hours_rel[::2])
    ax.set_title(
        "Leading-Outage Seasonal Fallback Example (Early Outage k=6h; Staleness Starts at 1)"
    )
    ax.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    generated["07_leading_outage_seasonal_fallback"] = _save_figure(
        fig, fig_dir, "07_leading_outage_seasonal_fallback"
    )

    # 8. Held-out two-burst outage example (k=6)
    tb_rng = derive_rng("viz", "two_burst", 6, sample_idx)
    tb_mask = generate_outage_mask("two_burst", 6, 24, rng=tb_rng)
    tb_corr = corrupt_traffic_sequence(clean_raw, tb_mask)
    tb_imp = causal_impute_with_precomputed_fallback(tb_corr, tb_mask, fallback_vals)
    tb_miss = tb_mask == 0

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(
        hours_rel,
        clean_raw,
        color="#999999",
        linestyle="--",
        linewidth=1.4,
        label="Original Traffic (Hidden During Bursts)",
    )
    ax.plot(
        hours_rel,
        tb_imp,
        marker="o",
        markersize=4.5,
        color="#6a51a3",
        linewidth=1.8,
        label="Causally Imputed Traffic (Held-Out Two-Burst)",
    )
    ax.scatter(
        hours_rel[tb_miss],
        tb_imp[tb_miss],
        color="#de2d26",
        s=70,
        zorder=5,
        label="Two-Burst Missing Slots (k=6h Total)",
    )
    ax.set_xticks(hours_rel[::2])
    ax.set_title("Held-Out Disjoint Two-Burst Outage Example (k=6h Total, Separated by >=1h)")
    ax.set_xlabel("Relative Hour Offset from Target t (hours)")
    ax.set_ylabel("Traffic Volume (vehicles/hour)")
    ax.legend(frameon=True)
    generated["08_held_out_two_burst_example"] = _save_figure(
        fig, fig_dir, "08_held_out_two_burst_example"
    )

    # 9. Empirical mixed-outage training distribution
    sc_counts = emp_dist["scenario_counts"]
    ordered_ids = ["clean"] + [
        sc.scenario_id
        for sc in SCENARIO_REGISTRY.values()
        if not sc.is_held_out and sc.scenario_id != "clean"
    ]
    vals = [sc_counts.get(sid, 0) for sid in ordered_ids]
    colors = ["#31a354"] + ["#2b8cbe"] * (len(ordered_ids) - 1)

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    bars = ax.bar(range(len(ordered_ids)), vals, color=colors, edgecolor="#333333", linewidth=0.6)
    ax.axhline(
        emp_dist["sample_count"] * 0.20,
        color="#006d2c",
        linestyle="--",
        linewidth=1.2,
        label="Expected Clean (20% = 2,724)",
    )
    ax.axhline(
        emp_dist["sample_count"] * 0.05,
        color="#08519c",
        linestyle=":",
        linewidth=1.4,
        label="Expected Per-Outage Cell (5% = 681)",
    )
    ax.set_xticks(range(len(ordered_ids)))
    ax.set_xticklabels(ordered_ids, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Observed Sample Count (Epoch 0, Seed 42)")
    ax.set_title("Empirical Mixed-Outage Training Distribution (13,620 Training Windows)")
    ax.legend(frameon=True)
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{int(h)}",
            (b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    generated["09_empirical_mixed_outage_distribution"] = _save_figure(
        fig, fig_dir, "09_empirical_mixed_outage_distribution"
    )

    # Save diagnostic metadata for reproduction
    diag_payload = {
        "demo_sample_index": sample_idx,
        "demo_window_start": str(start_ts),
        "demo_target_timestamp": str(target_ts),
        "clean_traffic_raw": clean_raw.tolist(),
        "calendar_shape": list(cal_feats.shape),
        "middle_k6_mask": mid_mask.tolist(),
        "middle_k6_imputed": mid_imp.tolist(),
        "middle_k6_raw_staleness": mid_raw_stale.tolist(),
        "early_k6_mask": early_mask.tolist(),
        "early_k6_imputed": early_imp.tolist(),
        "early_k6_raw_staleness": early_stale.tolist(),
        "two_burst_k6_mask": tb_mask.tolist(),
        "two_burst_k6_imputed": tb_imp.tolist(),
        "empirical_training_distribution": emp_dist,
    }
    (meta_dir / "robustness_plot_diagnostics.json").write_text(
        json.dumps(diag_payload, indent=2), encoding="utf-8"
    )
    return generated


def run_full_robustness_verification(
    config_path: str | Path = "configs/default.yaml",
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute complete D4 verification, benchmarking, manifest export, and plotting."""
    cfg = load_config(config_path)
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    figures_dir = resolve_project_path(cfg["paths"]["figures"]) / "robustness"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    raw_sha = compute_sha256(raw_path)
    prep_manifest = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    prep_fingerprint = prep_manifest["scientific_fingerprint_sha256"]

    seq_len = int(cfg["forecasting"]["sequence_length"])
    base_datasets = {
        "train": TrafficGuardWindowDataset(processed_dir / "train.npz", seq_len, 7),
        "validation": TrafficGuardWindowDataset(processed_dir / "validation.npz", seq_len, 7),
        "test": TrafficGuardWindowDataset(processed_dir / "test.npz", seq_len, 7),
    }
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    fallback_lookup = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")

    exp_seed = int(cfg["training"]["random_seeds"][0])
    eval_seed = int(cfg.get("robustness", {}).get("evaluation_seed", 2026))
    clean_prob = float(cfg.get("robustness", {}).get("training_clean_probability", 0.20))

    # 1. Fairness & reproducibility checks
    fairness = verify_cross_version_and_fairness(
        base_datasets=base_datasets,
        scaler=scaler,
        fallback_lookup=fallback_lookup,
        experiment_seed=exp_seed,
        eval_seed=eval_seed,
    )

    # 2. Empirical training distribution (V2, seed=42, epoch=0)
    v2_train = TrafficGuardRobustDataset(
        base_datasets["train"],
        "train",
        "V2",
        "train",
        scaler,
        fallback_lookup,
        experiment_seed=exp_seed,
        eval_seed=eval_seed,
        clean_probability=clean_prob,
        epoch=0,
    )
    empirical_dist = verify_empirical_training_distribution(v2_train)

    # 3. Scenario manifest (validation + test fixed evaluation masks)
    scenario_manifest = build_evaluation_scenario_manifest(
        partition_sample_ids={
            "validation": base_datasets["validation"].sample_ids,
            "test": base_datasets["test"].sample_ids,
        },
        preprocessing_fingerprint=prep_fingerprint,
        eval_seed=eval_seed,
        sequence_length=seq_len,
    )
    (metrics_dir / "scenario_manifest.json").write_text(
        json.dumps(scenario_manifest, indent=2), encoding="utf-8"
    )

    # 4. Benchmarks
    benchmark_report = benchmark_augmentation_and_loaders(
        base_datasets=base_datasets,
        scaler=scaler,
        fallback_lookup=fallback_lookup,
        batch_size=int(cfg["training"]["batch_size"]),
        device=str(cfg["training"]["device"]),
    )
    (metrics_dir / "augmentation_benchmark.json").write_text(
        json.dumps(benchmark_report, indent=2), encoding="utf-8"
    )

    # 5. Figures
    figures_generated: dict[str, dict[str, str]] = {}
    if generate_plots:
        figures_generated = generate_robustness_visualizations(
            train_base=base_datasets["train"],
            scaler=scaler,
            fallback_lookup=fallback_lookup,
            emp_dist=empirical_dist,
            output_dir=figures_dir,
        )

    verification_report = {
        "phase": "D4",
        "source_dataset_sha256": raw_sha,
        "preprocessing_fingerprint": prep_fingerprint,
        "experiment_seed": exp_seed,
        "evaluation_seed": eval_seed,
        "fairness_and_parity": fairness,
        "empirical_training_distribution": empirical_dist,
        "scenario_counts": {
            "principal": scenario_manifest["principal_scenario_count"],
            "held_out": scenario_manifest["held_out_scenario_count"],
            "total": scenario_manifest["total_scenario_count"],
        },
        "figures_generated": list(figures_generated.keys()),
    }
    (metrics_dir / "robustness_verification.json").write_text(
        json.dumps(verification_report, indent=2), encoding="utf-8"
    )
    return {
        "verification": verification_report,
        "benchmark": benchmark_report,
        "scenario_manifest": scenario_manifest,
    }
