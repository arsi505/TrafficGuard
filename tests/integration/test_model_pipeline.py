"""Integration tests connecting genuine D4 DataLoaders to D5 neural architectures."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from trafficguard.data.download import compute_sha256
from trafficguard.models import SUPPORTED_ARCHITECTURES, SUPPORTED_VERSIONS, build_model
from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.utils.config import load_config, resolve_project_path
from trafficguard.utils.reproducibility import set_global_seed

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
@pytest.mark.parametrize("ver", SUPPORTED_VERSIONS)
def test_real_d4_training_batch_forward_and_backward(arch: str, ver: str) -> None:
    """Verify every (architecture, version) pair runs forward + 1 Adam step on genuine D4 data."""
    cfg = load_config()
    batch_size = int(cfg["training"]["batch_size"])
    ds = TrafficGuardRobustDataset.from_config(
        split="train",
        version=ver.upper(),
        mode="train",
    )
    loader = create_robust_dataloader(ds, batch_size=batch_size, shuffle=False, device="cpu")
    bx, by = next(iter(loader))

    set_global_seed(42)
    model = build_model(arch, ver, cfg)
    assert bx.shape == (batch_size, 24, model.input_size)
    assert by.shape == (batch_size, 1)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    before = [p.detach().clone() for p in model.parameters()]

    opt.zero_grad()
    preds = model(bx)
    assert preds.shape == (batch_size, 1)
    assert torch.isfinite(preds).all()

    loss = nn.MSELoss()(preds, by)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    opt.step()

    assert any(
        not torch.equal(b, c.detach()) for b, c in zip(before, model.parameters(), strict=True)
    )


def test_real_d4_scenarios_and_artifact_preservation() -> None:
    """Verify models consume clean/early/middle/recent/random D4 inputs without altering D3/D4 artifacts."""
    cfg = load_config()
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])

    raw_before = compute_sha256(raw_path)
    prep_manifest = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )

    model = build_model("cnn_lstm", "v4", cfg)
    model.eval()
    for sid in ("clean", "early_k6", "middle_k6", "recent_k6", "random_k6"):
        ds = TrafficGuardRobustDataset.from_config(
            split="train", version="V4", mode="eval", scenario_id=sid
        )
        bx, _ = next(iter(create_robust_dataloader(ds, batch_size=16, shuffle=False, device="cpu")))
        with torch.inference_mode():
            out = model(bx)
        assert out.shape == (16, 1)
        assert torch.isfinite(out).all()

    assert compute_sha256(raw_path) == raw_before
    assert (
        prep_manifest["scientific_fingerprint_sha256"]
        == "464679c47e167877d4225d8f83dbcd082e2a916ea1859b5af7e52be0371d402b"
    )
