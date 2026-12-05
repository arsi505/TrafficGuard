"""Environment verification script for TrafficGuard (Phase D1).

Verifies the Python interpreter, required dependency imports and versions,
PyTorch CPU/CUDA tensor operations, automatic differentiation, a minimal
temporary optimizer smoke test, project directory layout, YAML configuration
loading, and writable output directories.

Note: The tiny temporary network used here is strictly an environment smoke
test and is NOT a TrafficGuard research model or forecasting experiment.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_IMPORTS: dict[str, str] = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "streamlit": "streamlit",
    "yaml": "PyYAML",
    "tqdm": "tqdm",
    "psutil": "psutil",
    "requests": "requests",
    "tensorboard": "tensorboard",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
    "pytest": "pytest",
    "pytest_cov": "pytest-cov",
    "ruff": "ruff",
    "trafficguard": "trafficguard",
}

REQUIRED_DIRECTORIES: list[str] = [
    "configs",
    "data/raw",
    "data/interim",
    "data/processed",
    "src/trafficguard",
    "src/trafficguard/data",
    "src/trafficguard/models",
    "src/trafficguard/robustness",
    "src/trafficguard/training",
    "src/trafficguard/evaluation",
    "src/trafficguard/utils",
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

WRITABLE_DIRECTORIES: list[str] = [
    "checkpoints",
    "logs",
    "results/metrics",
    "results/figures",
    "results/predictions",
    "results/benchmarks",
]


def _check_python_environment() -> dict[str, Any]:
    """Verify the active Python interpreter belongs to the project .venv."""
    exe_path = Path(sys.executable).resolve()
    expected_venv = (PROJECT_ROOT / ".venv").resolve()
    in_project_venv = expected_venv in exe_path.parents
    version_ok = sys.version_info >= (3, 11)
    return {
        "executable": str(exe_path),
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "in_project_venv": in_project_venv,
        "version_ok": version_ok,
        "passed": in_project_venv and version_ok,
    }


def _check_imports() -> dict[str, Any]:
    """Import all required libraries and record installed distribution versions."""
    packages: dict[str, dict[str, Any]] = {}
    all_ok = True
    for import_name, dist_name in REQUIRED_IMPORTS.items():
        try:
            module = importlib.import_module(import_name)
            try:
                version = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                version = getattr(module, "__version__", "unknown")
            packages[import_name] = {
                "distribution": dist_name,
                "version": version,
                "imported": True,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            packages[import_name] = {
                "distribution": dist_name,
                "version": None,
                "imported": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {"passed": all_ok, "packages": packages}


def _run_torch_smoke_on_device(device_str: str) -> dict[str, Any]:
    """Run tensor math, autograd, and a tiny temporary optimizer step on a device."""
    import torch
    import torch.nn as nn

    device = torch.device(device_str)
    torch.manual_seed(42)

    # 1. Basic tensor computation & matrix multiplication
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[2.0, 0.0], [1.0, 2.0]], device=device)
    matmul_res = a @ b
    expected = torch.tensor([[4.0, 4.0], [10.0, 8.0]], device=device)
    matmul_ok = bool(torch.allclose(matmul_res, expected))

    # 2. Automatic differentiation
    x_grad = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    y_grad = (x_grad**2).sum()
    y_grad.backward()
    autograd_ok = x_grad.grad is not None and bool(
        torch.allclose(x_grad.grad, torch.tensor([4.0, 6.0], device=device))
    )

    # 3. Minimal temporary neural network + optimizer step (smoke test only, not a research model)
    temp_net = nn.Sequential(nn.Linear(4, 2), nn.ReLU(), nn.Linear(2, 1)).to(device)
    optimizer = torch.optim.Adam(temp_net.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()

    inputs = torch.randn(8, 4, device=device)
    targets = torch.randn(8, 1, device=device)
    before_params = [p.detach().clone() for p in temp_net.parameters()]

    optimizer.zero_grad()
    preds = temp_net(inputs)
    loss = loss_fn(preds, targets)
    loss.backward()
    optimizer.step()

    params_updated = any(
        not torch.equal(prev, curr.detach())
        for prev, curr in zip(before_params, temp_net.parameters(), strict=True)
    )

    return {
        "device": device_str,
        "matmul_ok": matmul_ok,
        "autograd_ok": autograd_ok,
        "optimizer_step_ok": params_updated,
        "smoke_loss": float(loss.detach().cpu().item()),
        "passed": matmul_ok and autograd_ok and params_updated,
    }


def _check_pytorch() -> dict[str, Any]:
    """Verify PyTorch CPU execution and inspect CUDA availability and computation."""
    import torch

    cpu_result = _run_torch_smoke_on_device("cpu")

    cuda_available = False
    cuda_error: str | None = None
    cuda_device_name: str | None = None
    cuda_device_count = 0
    cuda_total_memory_mb: float | None = None
    cuda_smoke: dict[str, Any] | None = None

    try:
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            cuda_device_name = props.name
            cuda_total_memory_mb = round(props.total_memory / (1024**2), 2)
            cuda_smoke = _run_torch_smoke_on_device("cuda:0")
    except Exception as exc:  # noqa: BLE001
        cuda_error = f"{type(exc).__name__}: {exc}"

    cuda_passed = (not cuda_available) or (cuda_smoke is not None and cuda_smoke["passed"])

    return {
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cpu_smoke": cpu_result,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_device_name": cuda_device_name,
        "cuda_total_memory_mb": cuda_total_memory_mb,
        "cuda_smoke": cuda_smoke,
        "cuda_error": cuda_error,
        "selected_default_device": "cuda" if (cuda_available and cuda_passed) else "cpu",
        "passed": cpu_result["passed"] and cuda_passed,
    }


def _check_directories() -> dict[str, Any]:
    """Verify required directories exist and output directories are writable."""
    missing = [d for d in REQUIRED_DIRECTORIES if not (PROJECT_ROOT / d).is_dir()]
    writable_status: dict[str, bool] = {}
    for rel_dir in WRITABLE_DIRECTORIES:
        target = PROJECT_ROOT / rel_dir
        try:
            with tempfile.NamedTemporaryFile(dir=target, prefix=".write_test_", delete=True) as fh:
                fh.write(b"ok")
                fh.flush()
            writable_status[rel_dir] = True
        except OSError:
            writable_status[rel_dir] = False

    return {
        "missing_directories": missing,
        "writable_directories": writable_status,
        "passed": len(missing) == 0 and all(writable_status.values()),
    }


def _check_config() -> dict[str, Any]:
    """Load and validate key sections of configs/default.yaml."""
    import yaml

    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    if not config_path.is_file():
        return {"path": str(config_path), "loaded": False, "passed": False, "error": "Missing file"}

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    required_top_keys = [
        "project",
        "paths",
        "dataset",
        "forecasting",
        "splitting",
        "features",
        "training",
        "models",
        "robustness",
        "evaluation",
    ]
    missing_keys = [k for k in required_top_keys if k not in cfg]
    return {
        "path": str(config_path),
        "loaded": True,
        "missing_top_keys": missing_keys,
        "dataset_id": cfg.get("dataset", {}).get("dataset_id"),
        "sequence_length": cfg.get("forecasting", {}).get("sequence_length"),
        "passed": len(missing_keys) == 0,
    }


def run_verification(output_path: Path) -> dict[str, Any]:
    """Execute all environment checks and write a machine-readable JSON report."""
    python_info = _check_python_environment()
    imports_info = _check_imports()
    pytorch_info = (
        _check_pytorch()
        if imports_info["packages"]["torch"]["imported"]
        else {
            "passed": False,
            "error": "torch failed to import",
        }
    )
    directories_info = _check_directories()
    config_info = (
        _check_config()
        if imports_info["packages"]["yaml"]["imported"]
        else {
            "passed": False,
            "error": "PyYAML failed to import",
        }
    )

    overall_passed = all(
        [
            python_info["passed"],
            imports_info["passed"],
            pytorch_info["passed"],
            directories_info["passed"],
            config_info["passed"],
        ]
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "overall_passed": overall_passed,
        "note": "Temporary neural network used in PyTorch checks is an environment smoke test only.",
        "checks": {
            "python": python_info,
            "imports": imports_info,
            "pytorch": pytorch_info,
            "directories": directories_info,
            "config": config_info,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def main() -> int:
    """CLI entrypoint for TrafficGuard environment verification."""
    parser = argparse.ArgumentParser(description="Verify TrafficGuard D1 environment setup.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "logs" / "environment_verification.json",
        help="Path for the machine-readable JSON verification report.",
    )
    args = parser.parse_args()

    # Resolve relative paths against PROJECT_ROOT so CWD does not matter.
    out_path = args.output if args.output.is_absolute() else (PROJECT_ROOT / args.output)
    report = run_verification(out_path)

    py_check = report["checks"]["python"]
    torch_check = report["checks"]["pytorch"]
    print(f"Python: {py_check['version']} ({py_check['executable']})")
    print(f"Venv active: {py_check['in_project_venv']}")
    print(f"Imports passed: {report['checks']['imports']['passed']}")
    print(
        f"PyTorch: {torch_check.get('torch_version')} | "
        f"CUDA available: {torch_check.get('cuda_available')} | "
        f"Default device: {torch_check.get('selected_default_device')}"
    )
    if torch_check.get("cuda_available"):
        print(
            f"CUDA device: {torch_check.get('cuda_device_name')} "
            f"({torch_check.get('cuda_total_memory_mb')} MB)"
        )
    print(f"Directories passed: {report['checks']['directories']['passed']}")
    print(f"Config passed: {report['checks']['config']['passed']}")
    print(f"Report written to: {os.fspath(out_path)}")
    print(f"OVERALL PASSED: {report['overall_passed']}")

    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
