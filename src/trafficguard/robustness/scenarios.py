"""Centralized evaluation scenario registry, mixed-outage sampling, and mask manifests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from trafficguard.robustness.patterns import (
    PRINCIPAL_OUTAGE_PATTERNS,
    SUPPORTED_MISSING_COUNTS,
    derive_rng,
    generate_outage_mask,
)


@dataclass(frozen=True)
class OutageScenario:
    """Definition of a single principal or held-out evaluation outage condition."""

    scenario_id: str
    pattern: str
    missing_count: int
    missing_pct: float
    contiguous_duration_hours: int | None
    included_in_training_pool: bool
    is_held_out: bool


def build_scenario_registry(sequence_length: int = 24) -> dict[str, OutageScenario]:
    """Build the 21-condition scenario registry (17 principal + 4 held-out two-burst)."""
    registry: dict[str, OutageScenario] = {
        "clean": OutageScenario(
            scenario_id="clean",
            pattern="clean",
            missing_count=0,
            missing_pct=0.0,
            contiguous_duration_hours=0,
            included_in_training_pool=True,
            is_held_out=False,
        )
    }

    for pattern in PRINCIPAL_OUTAGE_PATTERNS:
        is_contiguous = pattern in {"early", "middle", "recent"}
        for k in SUPPORTED_MISSING_COUNTS:
            sid = f"{pattern}_k{k}"
            registry[sid] = OutageScenario(
                scenario_id=sid,
                pattern=pattern,
                missing_count=k,
                missing_pct=round(k / sequence_length * 100.0, 2),
                contiguous_duration_hours=k if is_contiguous else None,
                included_in_training_pool=True,
                is_held_out=False,
            )

    for k in SUPPORTED_MISSING_COUNTS:
        sid = f"two_burst_k{k}"
        registry[sid] = OutageScenario(
            scenario_id=sid,
            pattern="two_burst",
            missing_count=k,
            missing_pct=round(k / sequence_length * 100.0, 2),
            contiguous_duration_hours=None,
            included_in_training_pool=False,
            is_held_out=True,
        )

    return registry


SCENARIO_REGISTRY: dict[str, OutageScenario] = build_scenario_registry(sequence_length=24)


def get_scenario(scenario_id: str) -> OutageScenario:
    """Look up a registered outage scenario by ID."""
    if scenario_id not in SCENARIO_REGISTRY:
        raise ValueError(f"Unknown scenario_id {scenario_id!r}.")
    return SCENARIO_REGISTRY[scenario_id]


def resolve_scenario_id(pattern: str, missing_count: int) -> str:
    """Resolve canonical scenario_id from pattern and missing_count."""
    if pattern == "clean" and missing_count == 0:
        return "clean"
    sid = f"{pattern}_k{int(missing_count)}"
    if sid not in SCENARIO_REGISTRY:
        raise ValueError(
            f"No registered scenario for pattern={pattern!r}, missing_count={missing_count}."
        )
    return sid


def sample_training_scenario(
    experiment_seed: int,
    epoch: int,
    sample_id: int,
    clean_probability: float = 0.20,
    principal_patterns: tuple[str, ...] = PRINCIPAL_OUTAGE_PATTERNS,
    severities: tuple[int, ...] = SUPPORTED_MISSING_COUNTS,
) -> OutageScenario:
    """Deterministically sample a principal training outage scenario for (seed, epoch, sample_id).

    Held-out scenarios (e.g., two_burst) are strictly excluded from the training distribution.
    """
    if not (0.0 <= clean_probability <= 1.0):
        raise ValueError(f"clean_probability must be in [0, 1]; got {clean_probability}.")
    if "two_burst" in principal_patterns:
        raise ValueError("Held-out 'two_burst' pattern must never appear in training patterns.")

    config_tag = f"clean={clean_probability}|p={','.join(principal_patterns)}|k={','.join(map(str, severities))}"
    rng = derive_rng("train_scenario", experiment_seed, epoch, sample_id, config_tag)
    if float(rng.random()) < clean_probability:
        return SCENARIO_REGISTRY["clean"]

    pat_idx = int(rng.integers(0, len(principal_patterns)))
    sev_idx = int(rng.integers(0, len(severities)))
    sid = resolve_scenario_id(principal_patterns[pat_idx], int(severities[sev_idx]))
    return SCENARIO_REGISTRY[sid]


def generate_training_mask_for_sample(
    experiment_seed: int,
    epoch: int,
    sample_id: int,
    sequence_length: int = 24,
    clean_probability: float = 0.20,
) -> tuple[OutageScenario, np.ndarray]:
    """Deterministically generate training scenario and mask for a sample and epoch."""
    scenario = sample_training_scenario(
        experiment_seed=experiment_seed,
        epoch=epoch,
        sample_id=sample_id,
        clean_probability=clean_probability,
    )
    mask_rng = derive_rng(
        "train_mask",
        experiment_seed,
        epoch,
        sample_id,
        scenario.pattern,
        scenario.missing_count,
    )
    mask = generate_outage_mask(
        pattern=scenario.pattern,
        missing_count=scenario.missing_count,
        sequence_length=sequence_length,
        rng=mask_rng,
    )
    return scenario, mask


def generate_evaluation_masks(
    partition: str,
    sample_ids: np.ndarray,
    scenario: OutageScenario,
    eval_seed: int = 2026,
    sequence_length: int = 24,
) -> np.ndarray:
    """Deterministically generate fixed (N, L) uint8 masks for an evaluation partition & scenario."""
    n = len(sample_ids)
    masks = np.empty((n, sequence_length), dtype=np.uint8)
    for idx, sid in enumerate(sample_ids):
        rng = derive_rng(
            "eval_mask",
            eval_seed,
            partition,
            int(sid),
            scenario.scenario_id,
            scenario.pattern,
            scenario.missing_count,
        )
        masks[idx] = generate_outage_mask(
            pattern=scenario.pattern,
            missing_count=scenario.missing_count,
            sequence_length=sequence_length,
            rng=rng,
        )
    return masks


def mask_array_sha256(masks: np.ndarray) -> str:
    """Compute SHA-256 digest of a mask array's raw bytes and shape."""
    arr = np.ascontiguousarray(masks, dtype=np.uint8)
    hasher = hashlib.sha256()
    hasher.update(str(arr.shape).encode("utf-8"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def build_evaluation_scenario_manifest(
    partition_sample_ids: dict[str, np.ndarray],
    preprocessing_fingerprint: str,
    eval_seed: int = 2026,
    sequence_length: int = 24,
) -> dict[str, Any]:
    """Generate deterministic scenario manifest and mask checksums across partitions."""
    scenarios_list = [asdict(sc) for sc in SCENARIO_REGISTRY.values()]
    partition_masks_info: dict[str, dict[str, Any]] = {}

    for partition, sample_ids in partition_sample_ids.items():
        part_entry: dict[str, Any] = {
            "sample_count": int(len(sample_ids)),
            "sample_id_range": [int(sample_ids[0]), int(sample_ids[-1])] if len(sample_ids) else [],
            "scenarios": {},
        }
        for sid, scenario in SCENARIO_REGISTRY.items():
            masks = generate_evaluation_masks(
                partition=partition,
                sample_ids=sample_ids,
                scenario=scenario,
                eval_seed=eval_seed,
                sequence_length=sequence_length,
            )
            part_entry["scenarios"][sid] = {
                "shape": list(masks.shape),
                "total_missing_entries": int((masks == 0).sum()),
                "masks_sha256": mask_array_sha256(masks),
            }
        partition_masks_info[partition] = part_entry

    return {
        "evaluation_seed": eval_seed,
        "sequence_length": sequence_length,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "principal_scenario_count": sum(
            1 for sc in SCENARIO_REGISTRY.values() if not sc.is_held_out
        ),
        "held_out_scenario_count": sum(1 for sc in SCENARIO_REGISTRY.values() if sc.is_held_out),
        "total_scenario_count": len(SCENARIO_REGISTRY),
        "scenarios": scenarios_list,
        "partitions": partition_masks_info,
    }
