"""Thin dashboard adapter calling authoritative D4 outage simulation and reliability modules."""

from __future__ import annotations

from typing import Any

import numpy as np

from dashboard.services.dataset_service import load_frozen_scaler_and_profiles
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    OutageScenario,
    generate_evaluation_masks,
    get_scenario,
    mask_array_sha256,
    resolve_scenario_id,
)
from trafficguard.robustness.simulator import SimulatedSample, simulate_window
from trafficguard.utils.config import load_config


def list_supported_patterns_and_counts() -> dict[str, Any]:
    """Return scenario registry structure grouped cleanly for UI controls."""
    primary_patterns = ["clean", "random", "early", "middle", "recent"]
    held_out_patterns = ["two_burst"]
    severities = [0, 3, 6, 9, 12]
    return {
        "primary_patterns": primary_patterns,
        "held_out_patterns": held_out_patterns,
        "all_patterns": primary_patterns + held_out_patterns,
        "severities": severities,
        "scenarios": SCENARIO_REGISTRY,
    }


def simulate_window_for_dashboard(
    window_bundle: dict[str, Any],
    pattern: str,
    missing_count: int,
    simulation_mode: str = "reproduce_d7",
    custom_seed: int = 2026,
    config_path: str = "configs/default.yaml",
) -> dict[str, Any]:
    """Generate deterministic outage mask and V1-V4 tensors without hidden-value leakage."""
    if simulation_mode not in {"reproduce_d7", "interactive"}:
        raise ValueError(f"Invalid simulation_mode {simulation_mode!r}.")

    cfg = load_config(config_path)
    frozen_eval_seed = int(cfg["robustness"]["evaluation_seed"])
    seq_len = int(cfg["forecasting"]["sequence_length"])
    scaler, fallback = load_frozen_scaler_and_profiles(config_path)

    effective_count = 0 if pattern == "clean" else int(missing_count)
    if pattern != "clean" and effective_count == 0:
        effective_count = 3
    scenario_id = resolve_scenario_id(pattern, effective_count)
    scenario: OutageScenario = get_scenario(scenario_id)

    effective_seed = frozen_eval_seed if simulation_mode == "reproduce_d7" else int(custom_seed)
    mask_2d = generate_evaluation_masks(
        partition=str(window_bundle["partition"]),
        sample_ids=np.array([int(window_bundle["sample_id"])], dtype=np.int64),
        scenario=scenario,
        eval_seed=effective_seed,
        sequence_length=seq_len,
    )
    obs_mask = mask_2d[0]
    m_sha = mask_array_sha256(mask_2d)

    # Simulate all 4 experimental versions identically over this exact mask so version switches stay fair.
    results_by_version: dict[str, SimulatedSample] = {}
    inputs_by_version: dict[str, np.ndarray] = {}
    for ver in ("V1", "V2", "V3", "V4"):
        sim: SimulatedSample = simulate_window(
            traffic_raw=window_bundle["clean_traffic_raw"],
            calendar_features=window_bundle["calendar_features"],
            window_start_timestamp=window_bundle["window_start_timestamp"],
            target_normalized=window_bundle["target_normalized"],
            target_raw=window_bundle["target_raw"],
            target_timestamp=str(window_bundle["target_timestamp"]),
            observation_mask=obs_mask,
            scenario=scenario,
            version=ver,
            scaler=scaler,
            fallback_lookup=fallback,
        )
        results_by_version[ver] = sim
        inputs_by_version[ver] = sim.model_input

    v4_sim = results_by_version["V4"]
    return {
        "scenario_id": scenario.scenario_id,
        "pattern": scenario.pattern,
        "missing_count": scenario.missing_count,
        "is_held_out": scenario.is_held_out,
        "simulation_mode": simulation_mode,
        "seed_used": effective_seed,
        "mask_sha256": m_sha,
        "historical_timestamps": window_bundle["historical_timestamps"],
        "target_timestamp": window_bundle["target_timestamp"],
        "target_raw": window_bundle["target_raw"],
        "clean_traffic_raw": v4_sim.clean_traffic_raw,
        "corrupted_traffic_raw": v4_sim.corrupted_traffic_raw,
        "imputed_traffic_raw": v4_sim.imputed_traffic_raw,
        "observation_mask": v4_sim.observation_mask,
        "raw_staleness": v4_sim.raw_staleness,
        "normalized_staleness": v4_sim.normalized_staleness,
        "inputs_by_version": inputs_by_version,
        "results_by_version": results_by_version,
    }
