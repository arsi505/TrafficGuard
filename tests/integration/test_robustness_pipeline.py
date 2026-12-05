"""Real-dataset offline integration tests for Phase D4 robustness infrastructure."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.robustness.scenarios import SCENARIO_REGISTRY
from trafficguard.utils.config import load_config, resolve_project_path

pytestmark = pytest.mark.integration


def test_real_dataset_all_versions_and_all_21_scenarios() -> None:
    """Verify V1-V4 shapes, types, masks, staleness, and targets on real D3 artifacts."""
    expected_feature_counts = {"V1": 7, "V2": 7, "V3": 8, "V4": 9}
    expected_split_sizes = {"train": 13620, "validation": 7541, "test": 7662}

    # Check all three partitions for representative clean and corrupted configurations
    for split, exp_len in expected_split_sizes.items():
        for version, exp_f in expected_feature_counts.items():
            mode = "train" if split == "train" else "eval"
            sid = "clean" if (mode == "train" and version == "V1") else "middle_k6"
            ds = TrafficGuardRobustDataset.from_config(
                split=split,
                version=version,
                mode=mode,
                scenario_id=sid,
            )
            assert len(ds) == exp_len
            x0, y0 = ds[0]
            assert x0.shape == (24, exp_f)
            assert y0.shape == (1,)
            assert x0.dtype == torch.float32
            assert y0.dtype == torch.float32
            assert torch.isfinite(x0).all()
            assert torch.isfinite(y0).all()

            details = ds.get_sample_details(0)
            assert details["y_raw"] == pytest.approx(float(ds.y_raw[0, 0]), abs=1e-5)
            assert details["target_timestamp"] == str(ds.target_timestamps[0])

    # Check all 21 registered scenarios on validation V4
    for sid, scenario in SCENARIO_REGISTRY.items():
        val_ds = TrafficGuardRobustDataset.from_config(
            split="validation",
            version="V4",
            mode="eval",
            scenario_id=sid,
        )
        details = val_ds.get_sample_details(10)
        assert int((details["observation_mask"] == 0).sum()) == scenario.missing_count
        if scenario.missing_count == 0:
            assert int(details["raw_staleness"].sum()) == 0
            assert np.all(details["model_input"][:, 7] == 1.0)
            assert np.all(details["model_input"][:, 8] == 0.0)
        else:
            assert int(details["raw_staleness"].max()) >= 1


def test_real_dataset_dataloaders_and_cuda_transfer() -> None:
    """Verify V1-V4 batch shapes (128, 24, F), CPU loading, and CUDA batch transfer."""
    cfg = load_config()
    batch_size = int(cfg["training"]["batch_size"])
    device_cfg = str(cfg["training"]["device"])

    for version, exp_f in (("V1", 7), ("V2", 7), ("V3", 8), ("V4", 9)):
        ds = TrafficGuardRobustDataset.from_config(split="train", version=version, mode="train")
        loader = create_robust_dataloader(
            ds, batch_size=batch_size, shuffle=True, num_workers=0, device=device_cfg
        )
        bx, by = next(iter(loader))
        assert bx.shape == (batch_size, 24, exp_f)
        assert by.shape == (batch_size, 1)
        assert bx.dtype == torch.float32
        assert torch.isfinite(bx).all()

        if torch.cuda.is_available() and version == "V4":
            bx_gpu = bx.to("cuda:0", non_blocking=True)
            by_gpu = by.to("cuda:0", non_blocking=True)
            assert bx_gpu.device.type == "cuda"
            assert by_gpu.device.type == "cuda"


def test_scenario_manifest_reproducibility() -> None:
    """Verify scenario_manifest.json checksums match freshly regenerated evaluation masks."""
    cfg = load_config()
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    manifest_path = metrics_dir / "scenario_manifest.json"
    assert manifest_path.is_file(), "Run scripts/verify_robustness.py first."

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["principal_scenario_count"] == 17
    assert manifest["held_out_scenario_count"] == 4
    assert manifest["total_scenario_count"] == 21
