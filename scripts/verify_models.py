"""Verification script for all 12 TrafficGuard architecture-version combinations (Phase D5)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn

from trafficguard.data.download import compute_sha256
from trafficguard.models.factory import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_VERSIONS,
    build_model,
    build_model_from_metadata,
)
from trafficguard.models.inspection import inspect_model
from trafficguard.robustness.robust_dataset import (
    TrafficGuardRobustDataset,
    create_robust_dataloader,
)
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path
from trafficguard.utils.reproducibility import set_global_seed


def _verify_initialization_reproducibility(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify identical seed reproduces identical weights and distinct seeds differ."""
    results: dict[str, Any] = {}
    for arch in SUPPORTED_ARCHITECTURES:
        set_global_seed(42)
        m1 = build_model(arch, "v4", cfg)
        set_global_seed(42)
        m2 = build_model(arch, "v4", cfg)
        set_global_seed(123)
        m3 = build_model(arch, "v4", cfg)

        same_seed_equal = all(
            torch.equal(p1, p2) for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True)
        )
        diff_seed_differ = any(
            not torch.equal(p1, p3) for p1, p3 in zip(m1.parameters(), m3.parameters(), strict=True)
        )
        results[arch] = {
            "same_seed_identical": same_seed_equal,
            "different_seed_distinct": diff_seed_differ,
            "passed": same_seed_equal and diff_seed_differ,
        }
    return results


def _verify_forward_and_backward_on_device(
    arch: str,
    version: str,
    cfg: dict[str, Any],
    device: torch.device,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
) -> dict[str, Any]:
    """Verify forward inference (B=1,16,128) and one Adam backward/update step."""
    set_global_seed(42)
    model = build_model(arch, version, cfg).to(device)
    model.eval()

    shape_checks: dict[str, Any] = {}
    for bs in (1, 16, 128):
        x_in = batch_x[:bs].to(device) if bs <= batch_x.shape[0] else batch_x.to(device)
        with torch.inference_mode():
            out = model(x_in)
        shape_checks[f"batch_{bs}"] = {
            "input_shape": list(x_in.shape),
            "output_shape": list(out.shape),
            "dtype": str(out.dtype),
            "all_finite": bool(torch.isfinite(out).all().item()),
            "shape_ok": list(out.shape) == [x_in.shape[0], 1],
        }

    # Backpropagation & optimizer update diagnostic
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    loss_fn = nn.MSELoss()
    before_params = [p.detach().clone() for p in model.parameters()]

    x_train = batch_x.to(device)
    y_train = batch_y.to(device)
    optimizer.zero_grad()
    preds = model(x_train)
    loss = loss_fn(preds, y_train)
    loss.backward()

    grads_present = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    grads_finite = all(
        bool(torch.isfinite(p.grad).all().item()) for p in model.parameters() if p.grad is not None
    )
    grad_l2_norm = float(
        torch.sqrt(
            sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)
        ).item()
    )
    optimizer.step()

    params_updated = any(
        not torch.equal(prev, curr.detach())
        for prev, curr in zip(before_params, model.parameters(), strict=True)
    )

    all_fwd_ok = all(v["shape_ok"] and v["all_finite"] for v in shape_checks.values())
    return {
        "device": str(device),
        "forward_checks": shape_checks,
        "diagnostic_initial_mse": float(loss.detach().cpu().item()),
        "gradients_present": grads_present,
        "gradients_finite": grads_finite,
        "gradient_l2_norm": grad_l2_norm,
        "optimizer_updated_params": params_updated,
        "passed": all_fwd_ok and grads_present and grads_finite and params_updated,
    }


def _verify_synthetic_learning_sanity(cfg: dict[str, Any]) -> dict[str, Any]:
    """Bounded synthetic optimization check verifying loss reduction per architecture."""
    results: dict[str, Any] = {}
    set_global_seed(2026)
    # SYNTHETIC FIXTURE: Simple learnable linear combination of temporal signal
    x_syn = torch.randn(32, 24, 9, dtype=torch.float32)
    y_syn = (0.6 * x_syn[:, -1, 0] + 0.3 * x_syn[:, -2, 0] - 0.2 * x_syn[:, 0, 1]).unsqueeze(1)

    for arch in SUPPORTED_ARCHITECTURES:
        set_global_seed(42)
        model = build_model(arch, "v4", cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        loss_fn = nn.MSELoss()

        losses: list[float] = []
        for _step in range(30):
            optimizer.zero_grad()
            loss = loss_fn(model(x_syn), y_syn)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

        initial_loss = losses[0]
        final_loss = losses[-1]
        results[arch] = {
            "fixture_type": "synthetic_learnable_target_only",
            "steps": 30,
            "initial_mse": round(initial_loss, 6),
            "final_mse": round(final_loss, 6),
            "relative_reduction_pct": round((initial_loss - final_loss) / initial_loss * 100.0, 2),
            "passed": final_loss < initial_loss * 0.5,
        }
    return results


def _verify_serialization_roundtrip(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify temporary state_dict + metadata save/reload and CUDA->CPU mapping."""
    results: dict[str, Any] = {}
    x_probe = torch.randn(4, 24, 9, dtype=torch.float32)

    with tempfile.TemporaryDirectory(prefix="tg_ckpt_verify_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for arch in SUPPORTED_ARCHITECTURES:
            set_global_seed(42)
            src_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = build_model(arch, "v4", cfg).to(src_device)
            model.eval()
            with torch.inference_mode():
                expected_out = model(x_probe.to(src_device)).cpu()

            ckpt_path = tmp_path / f"{arch}_smoke.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture_config": model.get_architecture_config(),
                },
                ckpt_path,
            )
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            rebuilt = build_model_from_metadata(payload["architecture_config"])
            rebuilt.load_state_dict(payload["state_dict"])
            rebuilt.eval()
            with torch.inference_mode():
                reloaded_out = rebuilt(x_probe)

            max_diff = float(torch.max(torch.abs(expected_out - reloaded_out)).item())
            results[arch] = {
                "source_device": str(src_device),
                "reloaded_device": "cpu",
                "max_abs_prediction_diff": max_diff,
                "passed": max_diff < 1e-5,
            }
    return results


def run_model_verification(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Execute complete D5 model verification and export machine-readable artifacts."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    raw_path = resolve_project_path(cfg["paths"]["data_raw"]) / cfg["dataset"]["expected_filename"]
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    raw_sha = compute_sha256(raw_path)
    prep_fingerprint = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )["scientific_fingerprint_sha256"]

    # 1. Architecture summaries & parameter-count verification across all 12 combinations
    summaries: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    for arch in SUPPORTED_ARCHITECTURES:
        for ver in SUPPORTED_VERSIONS:
            model = build_model(arch, ver, cfg)
            info = inspect_model(model, batch_size=int(cfg["training"]["batch_size"]), device="cpu")
            info["version"] = ver.upper()
            summaries.append(info)
            param_rows.append(
                {
                    "architecture": arch,
                    "version": ver.upper(),
                    "input_size": info["input_size"],
                    "sequence_length": info["sequence_length"],
                    "actual_trainable_parameters": info["trainable_parameters"],
                    "analytical_parameters": info["analytical_total_parameters"],
                    "analytical_matches_actual": info["analytical_matches_actual"],
                    "parameter_storage_bytes": info["parameter_storage_bytes"],
                    "parameter_storage_kb": info["parameter_storage_kb"],
                }
            )

    (metrics_dir / "model_architecture_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    pd.DataFrame(param_rows).to_csv(metrics_dir / "model_parameter_counts.csv", index=False)

    # 2. Load genuine D4 training batches for V1-V4
    batch_size = int(cfg["training"]["batch_size"])
    version_batches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for ver in SUPPORTED_VERSIONS:
        ver_upper = ver.upper()
        ds = TrafficGuardRobustDataset.from_config(
            split="train",
            version=ver_upper,
            mode="train",
            config_path=config_path,
        )
        loader = create_robust_dataloader(
            ds, batch_size=batch_size, shuffle=False, num_workers=0, device="cpu"
        )
        version_batches[ver] = next(iter(loader))

    # Also verify representative clean, early, middle, recent, random scenarios on training split
    scenario_checks: dict[str, bool] = {}
    for sid in ("clean", "early_k6", "middle_k6", "recent_k6", "random_k6"):
        sc_ds = TrafficGuardRobustDataset.from_config(
            split="train",
            version="V4",
            mode="eval",
            scenario_id=sid,
            config_path=config_path,
        )
        bx, _ = next(
            iter(create_robust_dataloader(sc_ds, batch_size=16, shuffle=False, device="cpu"))
        )
        out = build_model("cnn_lstm", "v4", cfg)(bx)
        scenario_checks[sid] = list(out.shape) == [16, 1] and bool(torch.isfinite(out).all().item())

    # 3. CPU and CUDA forward/backward verification for all 12 combinations
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    combo_checks: dict[str, dict[str, Any]] = {}
    for arch in SUPPORTED_ARCHITECTURES:
        for ver in SUPPORTED_VERSIONS:
            bx, by = version_batches[ver]
            key = f"{arch}_{ver}"
            combo_checks[key] = {}
            for dev in devices:
                dev_label = "cuda" if dev.type == "cuda" else "cpu"
                combo_checks[key][dev_label] = _verify_forward_and_backward_on_device(
                    arch=arch,
                    version=ver,
                    cfg=cfg,
                    device=dev,
                    batch_x=bx,
                    batch_y=by,
                )

    init_repro = _verify_initialization_reproducibility(cfg)
    sanity_learning = _verify_synthetic_learning_sanity(cfg)
    serialization = _verify_serialization_roundtrip(cfg)

    all_passed = all(
        [
            all(r["analytical_matches_actual"] for r in param_rows),
            all(scenario_checks.values()),
            all(v["passed"] for d in combo_checks.values() for v in d.values()),
            all(v["passed"] for v in init_repro.values()),
            all(v["passed"] for v in sanity_learning.values()),
            all(v["passed"] for v in serialization.values()),
        ]
    )

    verification_payload = {
        "phase": "D5",
        "source_dataset_sha256": raw_sha,
        "preprocessing_fingerprint": prep_fingerprint,
        "cuda_available": bool(torch.cuda.is_available()),
        "all_checks_passed": all_passed,
        "parameter_verification": param_rows,
        "scenario_batch_checks": scenario_checks,
        "combination_forward_backward": combo_checks,
        "initialization_reproducibility": init_repro,
        "synthetic_learning_sanity": sanity_learning,
        "serialization_roundtrip": serialization,
    }
    (metrics_dir / "model_verification.json").write_text(
        json.dumps(verification_payload, indent=2), encoding="utf-8"
    )
    return verification_payload


def main() -> int:
    """CLI entrypoint for TrafficGuard Phase D5 model verification."""
    parser = argparse.ArgumentParser(description="Verify TrafficGuard D5 model architectures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    args = parser.parse_args()

    configure_logging()
    report = run_model_verification(config_path=args.config)
    print(f"All 12 model checks passed: {report['all_checks_passed']}")
    for row in report["parameter_verification"]:
        print(
            f"  {row['architecture']:8s} {row['version']} (F={row['input_size']}): "
            f"actual={row['actual_trainable_parameters']:,} | "
            f"analytical={row['analytical_parameters']:,} | "
            f"match={row['analytical_matches_actual']}"
        )
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
