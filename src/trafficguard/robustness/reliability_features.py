"""Staleness feature calculation and experimental version (V1-V4) assembly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trafficguard.data.features import STANDARD_FEATURE_ORDER
from trafficguard.data.scaling import TrafficVolumeScaler


@dataclass(frozen=True)
class ExperimentalVersionSpec:
    """Specification of a standardized TrafficGuard experimental configuration."""

    version: str
    num_features: int
    mixed_outage_training: bool
    uses_mask: bool
    uses_staleness: bool
    feature_names: tuple[str, ...]


EXPERIMENTAL_VERSIONS: dict[str, ExperimentalVersionSpec] = {
    "V1": ExperimentalVersionSpec(
        version="V1",
        num_features=7,
        mixed_outage_training=False,
        uses_mask=False,
        uses_staleness=False,
        feature_names=STANDARD_FEATURE_ORDER,
    ),
    "V2": ExperimentalVersionSpec(
        version="V2",
        num_features=7,
        mixed_outage_training=True,
        uses_mask=False,
        uses_staleness=False,
        feature_names=STANDARD_FEATURE_ORDER,
    ),
    "V3": ExperimentalVersionSpec(
        version="V3",
        num_features=8,
        mixed_outage_training=True,
        uses_mask=True,
        uses_staleness=False,
        feature_names=(*STANDARD_FEATURE_ORDER, "observation_mask"),
    ),
    "V4": ExperimentalVersionSpec(
        version="V4",
        num_features=9,
        mixed_outage_training=True,
        uses_mask=True,
        uses_staleness=True,
        feature_names=(*STANDARD_FEATURE_ORDER, "observation_mask", "staleness"),
    ),
}


def get_version_spec(version: str) -> ExperimentalVersionSpec:
    """Retrieve validated experimental version specification (V1-V4)."""
    if version not in EXPERIMENTAL_VERSIONS:
        raise ValueError(
            f"Unknown experimental version {version!r}; expected {tuple(EXPERIMENTAL_VERSIONS)}."
        )
    return EXPERIMENTAL_VERSIONS[version]


def compute_staleness(
    observation_mask: np.ndarray,
    sequence_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw elapsed missing hours and sequence-length-normalized staleness.

    For available observations (mask == 1), raw staleness is 0.
    For missing observations (mask == 0), raw staleness increments by +1 from the
    previous step (starting at 1 for leading outages at index 0).
    """
    mask = np.asarray(observation_mask, dtype=np.uint8)
    L = int(len(mask))
    norm_denom = float(sequence_length if sequence_length is not None else L)
    if norm_denom <= 0:
        raise ValueError("sequence_length must be positive for staleness normalization.")

    raw_staleness = np.empty(L, dtype=np.int32)
    current = 0
    for idx in range(L):
        if mask[idx] == 1:
            current = 0
        else:
            current += 1
        raw_staleness[idx] = current

    normalized_staleness = (raw_staleness.astype(np.float32) / np.float32(norm_denom)).astype(
        np.float32
    )
    return raw_staleness, normalized_staleness


def assemble_version_features(
    calendar_features: np.ndarray,
    imputed_traffic_raw: np.ndarray,
    scaler: TrafficVolumeScaler,
    observation_mask: np.ndarray,
    normalized_staleness: np.ndarray,
    version: str,
) -> np.ndarray:
    """Assemble (L, F) float32 model input tensor for version V1, V2, V3, or V4."""
    spec = get_version_spec(version)
    L = len(imputed_traffic_raw)
    if calendar_features.shape != (L, 6):
        raise ValueError(
            f"Expected calendar_features shape ({L}, 6); got {calendar_features.shape}."
        )

    scaled_traffic = np.asarray(scaler.transform(imputed_traffic_raw), dtype=np.float32).reshape(
        L, 1
    )
    cal = np.asarray(calendar_features, dtype=np.float32)
    channels: list[np.ndarray] = [scaled_traffic, cal]

    if spec.uses_mask:
        channels.append(np.asarray(observation_mask, dtype=np.float32).reshape(L, 1))
    if spec.uses_staleness:
        channels.append(np.asarray(normalized_staleness, dtype=np.float32).reshape(L, 1))

    features = np.concatenate(channels, axis=1).astype(np.float32, copy=False)
    if features.shape != (L, spec.num_features):
        raise AssertionError(
            f"Assembled feature shape {features.shape} != expected ({L}, {spec.num_features})."
        )
    if not np.isfinite(features).all():
        raise ValueError("Model-ready features contain NaN or infinite values.")
    return features
