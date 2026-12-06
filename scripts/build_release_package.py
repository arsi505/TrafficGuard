"""Build versioned TrafficGuard pretrained release ZIP and releases/artifact_manifest.json."""

from __future__ import annotations

import argparse
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trafficguard.data.download import compute_sha256
from trafficguard.utils.config import get_project_root, load_config, resolve_project_path

RELEASE_VERSION = "v1.0.0"


def collect_pretrained_app_files(root: Path) -> list[Path]:
    """Collect verified non-tracked artifacts required to run the pretrained dashboard & D7 archive views."""
    files: list[Path] = []

    # 1. Production neural best checkpoints + manifest + history (exclude optimizer latest_checkpoint.pt).
    prod_ckpt_root = root / "checkpoints" / "production"
    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver in ("V1", "V2", "V3", "V4"):
            for seed in (42, 123, 2026):
                seed_dir = prod_ckpt_root / arch / ver / f"seed_{seed}"
                for fname in ("best_model.pt", "run_manifest.json", "history.csv"):
                    p = seed_dir / fname
                    if not p.is_file():
                        raise FileNotFoundError(
                            f"Required production checkpoint artifact missing: {p}"
                        )
                    files.append(p)

    # 2. Production XGBoost baseline models.
    for b_name in ("xgboost_standard", "xgboost_robust"):
        for seed in (42, 123, 2026):
            b_dir = prod_ckpt_root / "baselines" / b_name / f"seed_{seed}"
            for fname in ("xgb_model.json", "xgb_metadata.json"):
                p = b_dir / fname
                if not p.is_file():
                    raise FileNotFoundError(f"Required XGBoost artifact missing: {p}")
                files.append(p)

    # 3. Interim cleaned CSV and prepared sequence NPZ archives.
    for rel in (
        "data/interim/traffic_cleaned.csv",
        "data/processed/train.npz",
        "data/processed/validation.npz",
        "data/processed/test.npz",
    ):
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required data artifact missing: {p}")
        files.append(p)

    # 4. Archived D7 predictions (shared context + 44 pickle-free run .npz files).
    pred_root = root / "results" / "predictions"
    ctx = pred_root / "test_shared_context.npz"
    if not ctx.is_file():
        raise FileNotFoundError(f"Required shared prediction context missing: {ctx}")
    files.append(ctx)
    run_preds = sorted((pred_root / "runs").glob("*.npz"))
    if len(run_preds) != 44:
        raise ValueError(f"Expected 44 prediction run archives; found {len(run_preds)}.")
    files.extend(run_preds)

    # 5. Architecture diagrams displayed by Architecture Explorer.
    for diag in sorted((root / "results" / "figures" / "architectures").glob("0[1-3]_*.png")):
        files.append(diag)

    return files


def build_release_bundle(
    version: str = RELEASE_VERSION,
    output_dir: str | Path = "dist",
    manifest_path: str | Path = "releases/artifact_manifest.json",
) -> dict[str, Any]:
    """Package pretrained artifacts into a portable ZIP archive and write artifact_manifest.json."""
    root = get_project_root()
    cfg = load_config("configs/default.yaml")
    out_dir = resolve_project_path(output_dir, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = resolve_project_path(manifest_path, root)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    files = collect_pretrained_app_files(root)
    zip_name = f"trafficguard-pretrained-{version}.zip"
    zip_path = out_dir / zip_name

    file_entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(
        zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for fpath in files:
            rel = str(fpath.resolve().relative_to(root.resolve())).replace("\\", "/")
            zf.write(fpath, arcname=rel)
            file_entries.append(
                {
                    "relative_path": rel,
                    "size_bytes": int(fpath.stat().st_size),
                    "sha256": compute_sha256(fpath),
                }
            )

    prep_fp = json.loads(
        (root / "data" / "processed" / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )["scientific_fingerprint_sha256"]
    val_fp = json.loads(
        (root / "results" / "metrics" / "validation_protocol_manifest.json").read_text(
            encoding="utf-8"
        )
    )["protocol_fingerprint"]
    lock = json.loads(
        (root / "results" / "metrics" / "experiment_protocol_lock.json").read_text(encoding="utf-8")
    )

    manifest = {
        "release_version": version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_attribution": (
            "Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B (CC BY 4.0)"
        ),
        "fingerprints": {
            "raw_dataset_sha256": lock["raw_dataset_sha256"],
            "preprocessing_fingerprint": prep_fp,
            "validation_protocol_fingerprint": val_fp,
            "experiment_protocol_git_commit": lock.get("git_commit"),
        },
        "counts": {
            "neural_checkpoints": 36,
            "xgboost_models": 6,
            "prediction_archives": 44,
            "total_packaged_files": len(file_entries),
        },
        "packages": {
            zip_name: {
                "filename": zip_name,
                "local_staging_path": f"dist/{zip_name}",
                "size_bytes": int(zip_path.stat().st_size),
                "size_mb": round(zip_path.stat().st_size / (1024**2), 2),
                "sha256": compute_sha256(zip_path),
                "supports": [
                    "Running all 8 TrafficGuard dashboard pages",
                    "Live CPU/CUDA forecasting with all 36 production neural checkpoints",
                    "Interactive & frozen D7 outage simulation",
                    "Archived D7 prediction equivalence checks",
                ],
                "excludes": [
                    "Virtual environment (.venv)",
                    "Training-resume optimizer states (latest_checkpoint.pt)",
                    "Raw UCI archive (restore separately via scripts/download_dataset.py for full 294-file audit)",
                ],
                "files": file_entries,
            }
        },
        "dataset_expected_filename": cfg["dataset"]["expected_filename"],
    }
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "zip_path": str(zip_path),
        "size_mb": manifest["packages"][zip_name]["size_mb"],
        "sha256": manifest["packages"][zip_name]["sha256"],
        "file_count": len(file_entries),
        "manifest_path": str(man_path),
    }


def main() -> int:
    """CLI entrypoint for building TrafficGuard release bundle."""
    parser = argparse.ArgumentParser(description="Build TrafficGuard pretrained release package.")
    parser.add_argument("--version", type=str, default=RELEASE_VERSION)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--manifest", type=Path, default=Path("releases/artifact_manifest.json"))
    args = parser.parse_args()

    res = build_release_bundle(
        version=args.version, output_dir=args.output_dir, manifest_path=args.manifest
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
