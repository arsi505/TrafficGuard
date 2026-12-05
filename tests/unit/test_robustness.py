"""Unit tests for Phase D4 robustness modules.

All data constructed in this file are small SYNTHETIC TEST FIXTURES with
independently known expected outputs; they are not real traffic data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.data.windowing import build_sliding_windows, save_partition_npz
from trafficguard.robustness.imputation import (
    HistoricalFallbackLookup,
    causal_impute,
    corrupt_traffic_sequence,
)
from trafficguard.robustness.patterns import (
    derive_rng,
    generate_outage_mask,
    validate_outage_request,
)
from trafficguard.robustness.reliability_features import (
    assemble_version_features,
    compute_staleness,
    get_version_spec,
)
from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    generate_evaluation_masks,
    get_scenario,
)


def _make_synthetic_profiles() -> dict[str, object]:
    """Build deterministic synthetic fallback profiles covering hierarchy branches."""
    return {
        "global": {"mean": 3000.0, "count": 100},
        "by_hour": {
            "0": {"mean": 800.0, "count": 10},
            "1": {"mean": 500.0, "count": 10},
            "2": {"mean": 400.0, "count": 0},  # count=0 -> falls back to global
        },
        "by_weekday_and_hour": {
            "0_0": {"weekday": 0, "weekday_name": "Monday", "hour": 0, "mean": 750.0, "count": 5},
            "0_1": {"weekday": 0, "weekday_name": "Monday", "hour": 1, "mean": 450.0, "count": 0},
        },
    }


def test_outage_validation_and_mask_positions() -> None:
    """SYNTHETIC FIXTURE: Verify valid/invalid configs and exact outage index placements."""
    assert generate_outage_mask("clean", 0, 24).tolist() == [1] * 24

    early = generate_outage_mask("early", 3, 24)
    assert early[:3].tolist() == [0, 0, 0]
    assert int((early == 0).sum()) == 3

    middle = generate_outage_mask("middle", 6, 24)
    # floor((24 - 6)/2) = 9 -> [9, 15)
    assert np.flatnonzero(middle == 0).tolist() == [9, 10, 11, 12, 13, 14]

    recent = generate_outage_mask("recent", 9, 24)
    assert np.flatnonzero(recent == 0).tolist() == list(range(15, 24))

    rand_a = generate_outage_mask("random", 12, 24, rng=derive_rng("u", "r", 1))
    rand_b = generate_outage_mask("random", 12, 24, rng=derive_rng("u", "r", 1))
    assert np.array_equal(rand_a, rand_b)
    assert int((rand_a == 0).sum()) == 12
    assert set(np.unique(rand_a).tolist()).issubset({0, 1})

    with pytest.raises(ValueError):
        validate_outage_request("clean", 3, 24)
    with pytest.raises(ValueError):
        validate_outage_request("early", 24, 24)
    with pytest.raises(ValueError):
        validate_outage_request("early", 0, 24)
    with pytest.raises(ValueError):
        validate_outage_request("unknown", 3, 24)
    with pytest.raises(ValueError):
        validate_outage_request("two_burst", 1, 24)


def test_two_burst_disjoint_separation_and_counts() -> None:
    """SYNTHETIC FIXTURE: Verify two-burst masks have >=1 available hour separating bursts."""
    for k in (3, 6, 9, 12):
        for sample_i in range(25):
            mask = generate_outage_mask("two_burst", k, 24, rng=derive_rng("tb_test", k, sample_i))
            assert int((mask == 0).sum()) == k
            zero_idx = np.flatnonzero(mask == 0)
            # Disjoint bursts mean there is at least one jump > 1 between consecutive zero indices
            gaps = np.diff(zero_idx)
            assert int((gaps > 1).sum()) == 1


def test_causal_imputation_and_fallback_hierarchy() -> None:
    """SYNTHETIC FIXTURE: Verify forward fill, non-mutation, and 3-tier fallback hierarchy."""
    profiles = _make_synthetic_profiles()
    lookup = HistoricalFallbackLookup(profiles)
    # 2024-01-01 is Monday (weekday=0):
    # idx 0 (00:00) -> weekday_and_hour 0_0 = 750.0
    # idx 1 (01:00) -> 0_1 count=0 -> by_hour 1 = 500.0
    # idx 2 (02:00) -> missing in wh and count=0 in by_hour -> global = 3000.0
    # idx 3 (03:00) -> observed 1200.0
    # idx 4 (04:00) -> missing -> forward-filled 1200.0
    # idx 5 (05:00) -> observed 1500.0
    ts = pd.date_range("2024-01-01 00:00:00", periods=6, freq="1h")
    raw = np.array([9999.0, 9999.0, 9999.0, 1200.0, 8888.0, 1500.0], dtype=np.float32)
    raw_copy = raw.copy()
    mask = np.array([0, 0, 0, 1, 0, 1], dtype=np.uint8)

    corrupted = corrupt_traffic_sequence(raw, mask)
    assert np.array_equal(raw, raw_copy)  # source unmodified
    assert np.isnan(corrupted[:3]).all()
    assert np.isnan(corrupted[4])

    imputed = causal_impute(corrupted, mask, ts, lookup)
    assert imputed.tolist() == [750.0, 500.0, 3000.0, 1200.0, 1200.0, 1500.0]
    assert np.isfinite(imputed).all()


def test_staleness_examples_and_normalization() -> None:
    """SYNTHETIC FIXTURE: Verify exact staleness reset and leading-outage conventions."""
    raw1, norm1 = compute_staleness(np.array([1, 1, 0, 0, 0, 1], dtype=np.uint8), sequence_length=6)
    assert raw1.tolist() == [0, 0, 1, 2, 3, 0]
    assert np.allclose(norm1, np.array([0, 0, 1 / 6, 2 / 6, 3 / 6, 0], dtype=np.float32))

    raw2, norm2 = compute_staleness(
        np.array([0, 0, 0, 1, 1, 0], dtype=np.uint8), sequence_length=24
    )
    assert raw2.tolist() == [1, 2, 3, 0, 0, 1]
    assert np.allclose(norm2, np.array([1 / 24, 2 / 24, 3 / 24, 0, 0, 1 / 24], dtype=np.float32))


def test_version_feature_schemas_and_clean_equivalence() -> None:
    """SYNTHETIC FIXTURE: Verify V1-V4 shapes, feature ordering, and calendar preservation."""
    train_df = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01", periods=4, freq="1h"),
            "traffic_volume": [1000.0, 2000.0, 3000.0, 4000.0],
        }
    )
    scaler = TrafficVolumeScaler.fit(train_df, source_dataset_sha256="syn")
    cal = np.ones((24, 6), dtype=np.float32) * 0.5
    imp = np.linspace(1000.0, 4000.0, 24, dtype=np.float32)
    clean_mask = np.ones(24, dtype=np.uint8)
    raw_st, norm_st = compute_staleness(clean_mask, 24)
    assert raw_st.sum() == 0

    assert get_version_spec("V1").num_features == 7
    assert get_version_spec("V2").num_features == 7
    assert get_version_spec("V3").num_features == 8
    assert get_version_spec("V4").num_features == 9

    x_v1 = assemble_version_features(cal, imp, scaler, clean_mask, norm_st, "V1")
    x_v2 = assemble_version_features(cal, imp, scaler, clean_mask, norm_st, "V2")
    x_v3 = assemble_version_features(cal, imp, scaler, clean_mask, norm_st, "V3")
    x_v4 = assemble_version_features(cal, imp, scaler, clean_mask, norm_st, "V4")

    assert x_v1.shape == (24, 7)
    assert x_v2.shape == (24, 7)
    assert x_v3.shape == (24, 8)
    assert x_v4.shape == (24, 9)
    assert np.array_equal(x_v1, x_v2)
    assert np.array_equal(x_v3[:, :7], x_v4[:, :7])
    assert np.all(x_v3[:, 7] == 1.0)
    assert np.all(x_v4[:, 7] == 1.0)
    assert np.all(x_v4[:, 8] == 0.0)
    assert np.array_equal(x_v4[:, 1:7], cal)


def test_robust_dataset_epoch_order_independence_and_dataloader(tmp_path) -> None:
    """SYNTHETIC FIXTURE: Verify set_epoch, fixed eval masks, order independence, and DataLoader."""
    n_obs = 40
    df = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01 00:00:00", periods=n_obs, freq="1h"),
            "traffic_volume": [1000.0 + i * 25.0 for i in range(n_obs)],
            "holiday": ["None"] * n_obs,
            "is_holiday": [0] * n_obs,
            "segment_id": [1] * n_obs,
        }
    )
    scaler = TrafficVolumeScaler.fit(df, source_dataset_sha256="syn")
    arr = build_sliding_windows(df, scaler=scaler, sequence_length=24, horizon=1)
    npz_path = save_partition_npz(arr, tmp_path / "syn_train.npz")
    base_ds = TrafficGuardWindowDataset(
        npz_path, expected_sequence_length=24, expected_num_features=7
    )
    lookup = HistoricalFallbackLookup(_make_synthetic_profiles())

    ds_a = TrafficGuardRobustDataset(
        base_ds, "train", "V4", "train", scaler, lookup, experiment_seed=42, epoch=0
    )
    ds_b = TrafficGuardRobustDataset(
        base_ds, "train", "V4", "train", scaler, lookup, experiment_seed=42, epoch=0
    )
    # Exact reproduction across instances
    assert torch.equal(ds_a[3][0], ds_b[3][0])

    # Epoch change produces different training masks
    masks_e0 = ds_a.observation_masks
    ds_a.set_epoch(1)
    masks_e1 = ds_a.observation_masks
    assert not np.array_equal(masks_e0, masks_e1)

    # Reverse iteration yields identical per-sample tensors (independent of iteration order)
    ds_a.set_epoch(0)
    seq_tensors = [ds_a[i][0] for i in range(len(ds_a))]
    rev_tensors = [ds_a[i][0] for i in reversed(range(len(ds_a)))]
    for i in range(len(ds_a)):
        assert torch.equal(seq_tensors[i], rev_tensors[len(ds_a) - 1 - i])

    # Evaluation mode produces fixed masks & forbids shuffle=True
    eval_ds = TrafficGuardRobustDataset(
        base_ds, "validation", "V3", "eval", scaler, lookup, eval_seed=2026, scenario_id="recent_k6"
    )
    expected_masks = generate_evaluation_masks(
        "validation", base_ds.sample_ids, get_scenario("recent_k6"), eval_seed=2026
    )
    assert np.array_equal(eval_ds.observation_masks, expected_masks)

    with pytest.raises(ValueError, match="shuffle=False"):
        create_robust_dataloader(eval_ds, batch_size=4, shuffle=True)

    loader = create_robust_dataloader(eval_ds, batch_size=8, shuffle=False, device="cpu")
    bx, by = next(iter(loader))
    assert bx.shape == (8, 24, 8)
    assert by.shape == (8, 1)
    assert bx.dtype == torch.float32
    assert len(SCENARIO_REGISTRY) == 21
