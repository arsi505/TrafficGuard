"""Automated environment smoke tests for TrafficGuard (Phase D1)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

import trafficguard

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_device_smoke(device: torch.device) -> None:
    """Verify tensor ops, autograd, and a minimal temporary optimizer step."""
    torch.manual_seed(42)

    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[2.0, 0.0], [1.0, 2.0]], device=device)
    expected = torch.tensor([[4.0, 4.0], [10.0, 8.0]], device=device)
    assert torch.allclose(a @ b, expected)

    x = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    y = (x**2).sum()
    y.backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.tensor([4.0, 6.0], device=device))

    # Tiny temporary network purely for D1 smoke testing (not a TrafficGuard model).
    net = nn.Sequential(nn.Linear(4, 2), nn.ReLU(), nn.Linear(2, 1)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in net.parameters()]

    optimizer.zero_grad()
    loss = nn.MSELoss()(net(torch.randn(8, 4, device=device)), torch.randn(8, 1, device=device))
    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(prev, curr.detach())
        for prev, curr in zip(before, net.parameters(), strict=True)
    )


def test_package_import() -> None:
    """Verify the editable trafficguard package is importable with version metadata."""
    assert trafficguard.__version__ == "0.1.0"
    for subpkg in ("data", "models", "robustness", "training", "evaluation", "utils"):
        mod = __import__(f"trafficguard.{subpkg}", fromlist=[subpkg])
        assert mod is not None


def test_default_config_parsing() -> None:
    """Verify configs/default.yaml loads and contains expected provisional sections."""
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    assert config_path.is_file()

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert cfg["project"]["name"] == "TrafficGuard"
    assert cfg["dataset"]["dataset_id"] == 492
    assert cfg["dataset"]["target_column"] == "traffic_volume"
    assert cfg["dataset"]["timestamp_column"] == "date_time"
    assert cfg["forecasting"]["sequence_length"] == 24
    assert cfg["forecasting"]["forecast_horizon"] == 1
    assert pytest.approx(1.0) == (
        cfg["splitting"]["train_ratio"]
        + cfg["splitting"]["val_ratio"]
        + cfg["splitting"]["test_ratio"]
    )
    assert len(cfg["features"]["standard_features"]) == 7
    assert len(cfg["features"]["reliability_features"]) == 2
    assert cfg["training"]["random_seeds"] == [42, 123, 2026]


def test_required_directory_structure() -> None:
    """Verify all required D1 project directories are present."""
    required = [
        "configs",
        "data/raw",
        "data/interim",
        "data/processed",
        "src/trafficguard",
        "scripts",
        "experiments/arslan",
        "experiments/faraz",
        "experiments/faria",
        "checkpoints",
        "results/metrics",
        "results/figures",
        "results/predictions",
        "results/benchmarks",
        "dashboard/pages",
        "dashboard/components",
        "dashboard/assets",
        "notebooks",
        "tests/unit",
        "tests/integration",
        "logs",
        "docs",
        "reports/arslan",
        "reports/faraz",
        "reports/faria",
        "presentations",
    ]
    missing = [rel for rel in required if not (PROJECT_ROOT / rel).is_dir()]
    assert missing == [], f"Missing required directories: {missing}"


def test_pytorch_cpu_execution() -> None:
    """Verify PyTorch tensor math, autograd, and optimizer step on CPU."""
    _run_device_smoke(torch.device("cpu"))


@pytest.mark.gpu
def test_pytorch_cuda_execution() -> None:
    """Verify PyTorch tensor math, autograd, and optimizer step on CUDA when supported."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable in this environment.")
    _run_device_smoke(torch.device("cuda:0"))
