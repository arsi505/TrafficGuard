"""Deterministic outage pattern generators and observation mask semantics."""

from __future__ import annotations

import hashlib

import numpy as np

PRINCIPAL_OUTAGE_PATTERNS: tuple[str, ...] = ("random", "early", "middle", "recent")
ALL_OUTAGE_PATTERNS: tuple[str, ...] = ("clean", "random", "early", "middle", "recent", "two_burst")
SUPPORTED_MISSING_COUNTS: tuple[int, ...] = (3, 6, 9, 12)


def derive_rng(namespace: str, *parts: object) -> np.random.Generator:
    """Create a process-independent, deterministic NumPy Generator via SHA-256."""
    material = "|".join([namespace, *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


def validate_outage_request(
    pattern: str,
    missing_count: int,
    sequence_length: int = 24,
) -> None:
    """Validate outage pattern name, sequence length, and missingness count."""
    if sequence_length < 2:
        raise ValueError(f"sequence_length must be >= 2; got {sequence_length}.")
    if pattern not in ALL_OUTAGE_PATTERNS:
        raise ValueError(f"Unsupported outage pattern {pattern!r}; expected {ALL_OUTAGE_PATTERNS}.")
    if not isinstance(missing_count, (int, np.integer)):
        raise TypeError(f"missing_count must be an integer; got {type(missing_count).__name__}.")
    k = int(missing_count)
    if pattern == "clean":
        if k != 0:
            raise ValueError(f"Clean pattern requires missing_count == 0; got {k}.")
        return
    if k < 1 or k >= sequence_length:
        raise ValueError(
            f"Pattern {pattern!r} requires 1 <= missing_count < sequence_length ({sequence_length}); got {k}."
        )
    if pattern == "two_burst" and k < 2:
        raise ValueError(f"Pattern 'two_burst' requires missing_count >= 2; got {k}.")


def generate_outage_mask(
    pattern: str,
    missing_count: int,
    sequence_length: int = 24,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a binary (L,) uint8 observation mask (1=available, 0=missing)."""
    validate_outage_request(
        pattern=pattern, missing_count=missing_count, sequence_length=sequence_length
    )
    k = int(missing_count)
    mask = np.ones(sequence_length, dtype=np.uint8)

    if pattern == "clean":
        return mask

    if pattern == "early":
        mask[:k] = 0
    elif pattern == "middle":
        start = (sequence_length - k) // 2
        mask[start : start + k] = 0
    elif pattern == "recent":
        mask[sequence_length - k :] = 0
    elif pattern == "random":
        if rng is None:
            raise ValueError("Pattern 'random' requires an explicit deterministic rng.")
        indices = rng.choice(sequence_length, size=k, replace=False)
        mask[indices] = 0
    elif pattern == "two_burst":
        if rng is None:
            raise ValueError("Pattern 'two_burst' requires an explicit deterministic rng.")
        # Split k into two positive contiguous blocks with >= 1 available observation between them
        b1 = int(rng.integers(1, k))
        b2 = k - b1
        valid_pairs: list[tuple[int, int]] = []
        for s1 in range(0, sequence_length - b1 - b2):
            for s2 in range(s1 + b1 + 1, sequence_length - b2 + 1):
                valid_pairs.append((s1, s2))
        if not valid_pairs:
            raise ValueError(
                f"No valid disjoint two-burst placement for L={sequence_length}, k={k}."
            )
        s1, s2 = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
        mask[s1 : s1 + b1] = 0
        mask[s2 : s2 + b2] = 0

    if int((mask == 0).sum()) != k:
        raise AssertionError(
            f"Generated mask for {pattern} k={k} has {(mask == 0).sum()} missing steps."
        )
    return mask
