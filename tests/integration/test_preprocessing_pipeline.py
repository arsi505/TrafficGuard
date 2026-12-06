"""Offline integration tests for the complete D3 pipeline on the real UCI dataset."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from scripts.prepare_dataset import run_preprocessing_pipeline

from trafficguard.data.dataset import TrafficGuardWindowDataset, create_dataloader
from trafficguard.data.download import compute_sha256
from trafficguard.data.features import STANDARD_FEATURE_ORDER
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.data.schema import load_raw_csv
from trafficguard.utils.config import load_config, resolve_project_path

pytestmark = pytest.mark.integration


def test_real_dataset_prepared_artifacts_and_alignment() -> None:
    """Verify real-data D3 outputs, shapes, NaN-freedom, alignment, and DataLoaders."""
    cfg = load_config()
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])

    raw_sha = compute_sha256(raw_path)
    manifest = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    split_manifest = json.loads((processed_dir / "split_manifest.json").read_text(encoding="utf-8"))

    assert manifest["source_dataset"]["sha256"] == raw_sha
    assert manifest["cleaning_report"]["final_unique_timestamps"] == 40575
    assert manifest["preprocessing_config"]["feature_order"] == list(STANDARD_FEATURE_ORDER)

    expected_splits = {
        "train": (13620, "2012-10-02T09:00:00", "2016-11-20T05:00:00"),
        "validation": (7541, "2016-11-20T06:00:00", "2017-10-26T17:00:00"),
        "test": (7662, "2017-10-26T18:00:00", "2018-09-30T23:00:00"),
    }

    # Build lookup from raw CSV to confirm genuine target alignment
    raw_df = load_raw_csv(raw_path)
    raw_lookup = dict(
        zip(raw_df["date_time"].astype(str), raw_df["traffic_volume"].astype(float), strict=True)
    )

    for split_name, (exp_n, exp_start, exp_end) in expected_splits.items():
        part_meta = split_manifest["partitions"][split_name]
        assert part_meta["start_timestamp"] == exp_start
        assert part_meta["end_timestamp"] == exp_end

        npz_path = processed_dir / f"{split_name}.npz"
        ds = TrafficGuardWindowDataset(
            npz_path, expected_sequence_length=24, expected_num_features=7
        )
        assert len(ds) == exp_n
        assert ds.X.dtype == torch.float32
        assert ds.y.dtype == torch.float32
        assert torch.isfinite(ds.X).all()
        assert torch.isfinite(ds.y).all()

        # Verify inverse transformation round trip across the entire partition
        restored = scaler.inverse_transform(ds.y.numpy())
        assert np.allclose(restored, ds.y_raw, atol=1e-2)

        # Verify genuine sample alignment against the raw CSV
        rec0 = ds.get_record(0)
        ts_key = rec0["target_timestamp"].replace("T", " ")
        assert rec0["y_raw"] == pytest.approx(raw_lookup[ts_key], abs=1e-4)

        # Verify DataLoader execution & deterministic val/test ordering
        dl = create_dataloader(
            ds,
            batch_size=int(cfg["training"]["batch_size"]),
            shuffle=(split_name == "train"),
            num_workers=0,
            device=str(cfg["training"]["device"]),
        )
        bx, by = next(iter(dl))
        assert bx.shape == (128, 24, 7)
        assert by.shape == (128, 1)

        if split_name in {"validation", "test"}:
            assert np.all(ds.target_timestamps[:-1] < ds.target_timestamps[1:])

        if torch.cuda.is_available() and split_name == "train":
            assert bx.to("cuda:0").device.type == "cuda"


def test_real_dataset_preprocessing_determinism_and_raw_preservation() -> None:
    """Verify repeated pipeline execution reproduces identical scientific fingerprint & hashes."""
    cfg = load_config()
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])

    before_sha = compute_sha256(raw_path)
    manifest_path = processed_dir / "preprocessing_manifest.json"
    original_manifest_bytes = manifest_path.read_bytes()
    prev_manifest = json.loads(original_manifest_bytes)

    try:
        summary = run_preprocessing_pipeline(generate_plots=False, write_summary=False)
    finally:
        # The deterministic replay rewrites provenance metadata; retain its exact original bytes.
        manifest_path.write_bytes(original_manifest_bytes)
    after_sha = compute_sha256(raw_path)

    assert after_sha == before_sha
    assert (
        summary["scientific_fingerprint_sha256"] == prev_manifest["scientific_fingerprint_sha256"]
    )
    for key in ("train_npz", "validation_npz", "test_npz", "scaler", "historical_profiles"):
        assert summary["outputs"][key]["sha256"] == prev_manifest["outputs"][key]["sha256"]
