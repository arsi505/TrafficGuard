"""End-to-end single-sample and vectorized batch outage simulation pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import (
    HistoricalFallbackLookup,
    causal_impute_with_precomputed_fallback,
    corrupt_traffic_sequence,
)
from trafficguard.robustness.reliability_features import (
    assemble_version_features,
    compute_staleness,
    get_version_spec,
)
from trafficguard.robustness.scenarios import OutageScenario


@dataclass(frozen=True)
class SimulatedSample:
    """Complete diagnostic and model-ready outputs for one simulated window."""

    model_input: np.ndarray
    target_normalized: np.ndarray
    target_raw: float
    target_timestamp: str
    observation_mask: np.ndarray
    raw_staleness: np.ndarray
    normalized_staleness: np.ndarray
    corrupted_traffic_raw: np.ndarray
    imputed_traffic_raw: np.ndarray
    clean_traffic_raw: np.ndarray
    scenario_id: str
    pattern: str
    missing_count: int


def simulate_window(
    traffic_raw: np.ndarray,
    calendar_features: np.ndarray,
    window_start_timestamp: np.datetime64 | pd.Timestamp,
    target_normalized: np.ndarray,
    target_raw: float,
    target_timestamp: str,
    observation_mask: np.ndarray,
    scenario: OutageScenario,
    version: str,
    scaler: TrafficVolumeScaler,
    fallback_lookup: HistoricalFallbackLookup,
) -> SimulatedSample:
    """Apply controlled outage mask, causal imputation, staleness, and versioned scaling."""
    L = len(traffic_raw)
    start_ts = pd.Timestamp(window_start_timestamp)
    hist_timestamps = pd.date_range(start=start_ts, periods=L, freq="1h")
    fallback_vals = np.array(
        [fallback_lookup.lookup(int(ts.day_of_week), int(ts.hour)) for ts in hist_timestamps],
        dtype=np.float32,
    )

    corrupted = corrupt_traffic_sequence(traffic_raw, observation_mask)
    imputed = causal_impute_with_precomputed_fallback(corrupted, observation_mask, fallback_vals)
    raw_staleness, norm_staleness = compute_staleness(observation_mask, sequence_length=L)
    model_input = assemble_version_features(
        calendar_features=calendar_features,
        imputed_traffic_raw=imputed,
        scaler=scaler,
        observation_mask=observation_mask,
        normalized_staleness=norm_staleness,
        version=version,
    )

    return SimulatedSample(
        model_input=model_input,
        target_normalized=np.asarray(target_normalized, dtype=np.float32),
        target_raw=float(target_raw),
        target_timestamp=target_timestamp,
        observation_mask=np.asarray(observation_mask, dtype=np.uint8),
        raw_staleness=raw_staleness,
        normalized_staleness=norm_staleness,
        corrupted_traffic_raw=corrupted,
        imputed_traffic_raw=imputed,
        clean_traffic_raw=np.asarray(traffic_raw, dtype=np.float32).copy(),
        scenario_id=scenario.scenario_id,
        pattern=scenario.pattern,
        missing_count=scenario.missing_count,
    )


def simulate_batch_vectorized(
    traffic_raw_matrix: np.ndarray,
    calendar_tensor: np.ndarray,
    masks: np.ndarray,
    fallback_matrix: np.ndarray,
    scaler: TrafficVolumeScaler,
    version: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal corruption, imputation, staleness, and feature assembly over (N, L).

    Hidden values at mask == 0 are masked to NaN before entering the causal loop so they
    can never leak into imputed values or model features.
    """
    spec = get_version_spec(version)
    n, L = traffic_raw_matrix.shape
    corrupted = np.where(masks == 1, traffic_raw_matrix, np.float32(np.nan)).astype(np.float32)

    imputed = np.empty((n, L), dtype=np.float32)
    raw_staleness = np.zeros((n, L), dtype=np.int32)
    last_genuine = np.full(n, np.nan, dtype=np.float32)
    has_genuine = np.zeros(n, dtype=bool)
    curr_stale = np.zeros(n, dtype=np.int32)

    for t in range(L):
        obs_t = masks[:, t] == 1
        miss_t = ~obs_t

        last_genuine[obs_t] = corrupted[obs_t, t]
        has_genuine[obs_t] = True
        curr_stale[obs_t] = 0
        curr_stale[miss_t] += 1
        raw_staleness[:, t] = curr_stale

        use_ff = miss_t & has_genuine
        use_fb = miss_t & (~has_genuine)
        imputed[obs_t, t] = corrupted[obs_t, t]
        imputed[use_ff, t] = last_genuine[use_ff]
        imputed[use_fb, t] = fallback_matrix[use_fb, t]

    if not np.isfinite(imputed).all():
        raise ValueError("Vectorized causal imputation produced non-finite values.")

    norm_staleness = (raw_staleness.astype(np.float32) / np.float32(L)).astype(np.float32)
    scaled_imputed = np.asarray(scaler.transform(imputed), dtype=np.float32)[:, :, None]

    channels: list[np.ndarray] = [scaled_imputed, calendar_tensor]
    if spec.uses_mask:
        channels.append(masks.astype(np.float32)[:, :, None])
    if spec.uses_staleness:
        channels.append(norm_staleness[:, :, None])

    model_inputs = np.concatenate(channels, axis=2).astype(np.float32, copy=False)
    if model_inputs.shape != (n, L, spec.num_features):
        raise AssertionError(
            f"Vectorized shape {model_inputs.shape} != expected ({n}, {L}, {spec.num_features})."
        )
    if not np.isfinite(model_inputs).all():
        raise ValueError("Model-ready vectorized inputs contain NaN or infinite values.")

    return model_inputs, imputed, raw_staleness, norm_staleness
