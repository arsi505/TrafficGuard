"""Mandatory adversarial causal and leakage regression tests (Tests A-H) for Phase D4."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from trafficguard.data.dataset import TrafficGuardWindowDataset
from trafficguard.data.download import compute_sha256
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.data.windowing import build_sliding_windows, save_partition_npz
from trafficguard.robustness.imputation import (
    HistoricalFallbackLookup,
    causal_impute,
    corrupt_traffic_sequence,
)
from trafficguard.robustness.patterns import generate_outage_mask
from trafficguard.robustness.reliability_features import (
    assemble_version_features,
    compute_staleness,
)
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    get_scenario,
    sample_training_scenario,
)
from trafficguard.utils.config import load_config, resolve_project_path


def _synth_lookup() -> HistoricalFallbackLookup:
    return HistoricalFallbackLookup(
        {
            "global": {"mean": 2500.0, "count": 50},
            "by_hour": {"0": {"mean": 900.0, "count": 10}, "1": {"mean": 700.0, "count": 10}},
            "by_weekday_and_hour": {
                "0_0": {"weekday": 0, "hour": 0, "mean": 850.0, "count": 5},
                "0_1": {"weekday": 0, "hour": 1, "mean": 650.0, "count": 5},
            },
        }
    )


def _synth_scaler() -> TrafficVolumeScaler:
    df = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01", periods=4, freq="1h"),
            "traffic_volume": [1000.0, 2000.0, 3000.0, 4000.0],
        }
    )
    return TrafficVolumeScaler.fit(df, source_dataset_sha256="syn")


def test_a_hidden_value_independence() -> None:
    """Test A: Two sequences differing ONLY in masked positions yield identical model inputs."""
    ts = pd.date_range("2024-01-01 00:00:00", periods=24, freq="1h")
    mask = generate_outage_mask("middle", 6, 24)
    seq_a = np.full(24, 1500.0, dtype=np.float32)
    seq_b = seq_a.copy()
    seq_b[mask == 0] = 999999.0  # Extreme perturbation inside artificially missing positions

    lookup = _synth_lookup()
    scaler = _synth_scaler()
    cal = np.zeros((24, 6), dtype=np.float32)

    imp_a = causal_impute(corrupt_traffic_sequence(seq_a, mask), mask, ts, lookup)
    imp_b = causal_impute(corrupt_traffic_sequence(seq_b, mask), mask, ts, lookup)
    _, norm_st = compute_staleness(mask, 24)

    feat_a = assemble_version_features(cal, imp_a, scaler, mask, norm_st, "V4")
    feat_b = assemble_version_features(cal, imp_b, scaler, mask, norm_st, "V4")
    assert np.array_equal(feat_a, feat_b)


def test_b_future_observation_independence() -> None:
    """Test B: Changing an observed value AFTER an earlier outage leaves earlier imputation identical."""
    ts = pd.date_range("2024-01-01 00:00:00", periods=24, freq="1h")
    mask = generate_outage_mask("early", 6, 24)  # missing [0..5], observed [6..23]
    seq_a = np.full(24, 2000.0, dtype=np.float32)
    seq_b = seq_a.copy()
    seq_b[6:] = 7777.0  # Change future observations after the early outage

    lookup = _synth_lookup()
    imp_a = causal_impute(corrupt_traffic_sequence(seq_a, mask), mask, ts, lookup)
    imp_b = causal_impute(corrupt_traffic_sequence(seq_b, mask), mask, ts, lookup)

    assert np.array_equal(imp_a[:6], imp_b[:6])


def test_c_target_independence(tmp_path) -> None:
    """Test C: Changing prediction targets leaves generated masks and model inputs unchanged."""
    n_obs = 30
    df_a = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01", periods=n_obs, freq="1h"),
            "traffic_volume": [1000.0 + i * 10.0 for i in range(n_obs)],
            "holiday": ["None"] * n_obs,
            "is_holiday": [0] * n_obs,
            "segment_id": [1] * n_obs,
        }
    )
    df_b = df_a.copy()
    df_b.loc[24:, "traffic_volume"] = 9500.0  # Change prediction targets [24..29]

    scaler = _synth_scaler()
    arr_a = build_sliding_windows(df_a, scaler=scaler, sequence_length=24, horizon=1)
    arr_b = build_sliding_windows(df_b, scaler=scaler, sequence_length=24, horizon=1)
    base_a = TrafficGuardWindowDataset(save_partition_npz(arr_a, tmp_path / "a.npz"))
    base_b = TrafficGuardWindowDataset(save_partition_npz(arr_b, tmp_path / "b.npz"))
    lookup = _synth_lookup()

    # Sample 0 has identical history [0..23] while target at index 24 changed
    rob_a = TrafficGuardRobustDataset(
        base_a, "validation", "V4", "eval", scaler, lookup, eval_seed=2026, scenario_id="random_k6"
    )
    rob_b = TrafficGuardRobustDataset(
        base_b, "validation", "V4", "eval", scaler, lookup, eval_seed=2026, scenario_id="random_k6"
    )
    assert np.array_equal(rob_a.observation_masks[0], rob_b.observation_masks[0])
    assert np.array_equal(rob_a[0][0].numpy(), rob_b[0][0].numpy())
    assert rob_a[0][1].item() != rob_b[0][1].item()


def test_d_evaluation_data_independence() -> None:
    """Test D: Validation/test execution cannot refit or modify frozen scaler or fallback profiles."""
    cfg = load_config()
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    scaler_before = compute_sha256(processed_dir / "scaler.json")
    prof_before = compute_sha256(processed_dir / "historical_profiles.json")

    val_ds = TrafficGuardRobustDataset.from_config(
        split="validation", version="V4", mode="eval", scenario_id="middle_k9"
    )
    _ = val_ds[0]

    assert compute_sha256(processed_dir / "scaler.json") == scaler_before
    assert compute_sha256(processed_dir / "historical_profiles.json") == prof_before


def test_e_leading_outage_uses_training_timestamp_fallback() -> None:
    """Test E: Leading missing slots use training-derived weekday/hour fallback, never hidden/future."""
    ts = pd.date_range("2024-01-01 00:00:00", periods=6, freq="1h")  # Monday 00:00, 01:00
    mask = np.array([0, 0, 1, 1, 1, 1], dtype=np.uint8)
    raw = np.array([9999.0, 9999.0, 5000.0, 5000.0, 5000.0, 5000.0], dtype=np.float32)
    imputed = causal_impute(corrupt_traffic_sequence(raw, mask), mask, ts, _synth_lookup())
    assert imputed[0] == pytest.approx(850.0)  # weekday 0, hour 0
    assert imputed[1] == pytest.approx(650.0)  # weekday 0, hour 1
    assert imputed[2] == pytest.approx(5000.0)


def test_f_experimental_parity_across_v2_v3_v4(tmp_path) -> None:
    """Test F: Equivalent V2, V3, V4 schedules yield identical first 7 channels and targets."""
    n_obs = 32
    df = pd.DataFrame(
        {
            "date_time": pd.date_range("2024-01-01", periods=n_obs, freq="1h"),
            "traffic_volume": [1200.0 + i * 30.0 for i in range(n_obs)],
            "holiday": ["None"] * n_obs,
            "is_holiday": [0] * n_obs,
            "segment_id": [1] * n_obs,
        }
    )
    scaler = _synth_scaler()
    arr = build_sliding_windows(df, scaler=scaler, sequence_length=24, horizon=1)
    base = TrafficGuardWindowDataset(save_partition_npz(arr, tmp_path / "p.npz"))
    lookup = _synth_lookup()

    v2 = TrafficGuardRobustDataset(
        base, "train", "V2", "train", scaler, lookup, experiment_seed=42, epoch=2
    )
    v3 = TrafficGuardRobustDataset(
        base, "train", "V3", "train", scaler, lookup, experiment_seed=42, epoch=2
    )
    v4 = TrafficGuardRobustDataset(
        base, "train", "V4", "train", scaler, lookup, experiment_seed=42, epoch=2
    )

    for idx in range(len(base)):
        x2, y2 = v2[idx]
        x3, y3 = v3[idx]
        x4, y4 = v4[idx]
        assert np.array_equal(x2.numpy(), x3[:, :7].numpy())
        assert np.array_equal(x2.numpy(), x4[:, :7].numpy())
        assert np.array_equal(x3[:, 7].numpy(), x4[:, 7].numpy())
        assert y2.item() == y3.item() == y4.item()


def test_g_held_out_scenario_isolation() -> None:
    """Test G: Held-out two-burst generator is strictly isolated from mixed-outage training."""
    for k in (3, 6, 9, 12):
        sc = get_scenario(f"two_burst_k{k}")
        assert sc.is_held_out is True
        assert sc.included_in_training_pool is False

    with pytest.raises(ValueError, match="Held-out 'two_burst'"):
        sample_training_scenario(42, 0, 0, principal_patterns=("random", "two_burst"))

    for sample_id in range(2000):
        sc = sample_training_scenario(experiment_seed=42, epoch=0, sample_id=sample_id)
        assert not sc.is_held_out
        assert sc.pattern != "two_burst"
        assert sc in SCENARIO_REGISTRY.values()


def test_h_clean_d3_artifact_integrity() -> None:
    """Test H: Raw dataset and D3 scientific artifacts preserve exact verified checksums."""
    cfg = load_config()
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    manifest = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )

    assert (
        compute_sha256(raw_path)
        == "0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07"
    )
    assert (
        manifest["scientific_fingerprint_sha256"]
        == "464679c47e167877d4225d8f83dbcd082e2a916ea1859b5af7e52be0371d402b"
    )
    for key, info in manifest["outputs"].items():
        if key == "interim_cleaned_csv":
            continue
        actual_sha = compute_sha256(resolve_project_path(info["path"]))
        assert actual_sha == info["sha256"], f"Checksum mismatch on {key}"
