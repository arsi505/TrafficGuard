"""CLI entrypoint for training or resuming a single TrafficGuard neural run."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from trafficguard.models.factory import SUPPORTED_ARCHITECTURES, SUPPORTED_VERSIONS
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import resolve_checkpoint_dir
from trafficguard.training.trainer import train_single_experiment
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Train, resume, restart, or validate a single TrafficGuard run."""
    parser = argparse.ArgumentParser(
        description="Train one TrafficGuard (architecture, version, seed) run."
    )
    parser.add_argument("--arch", required=True, choices=list(SUPPORTED_ARCHITECTURES))
    parser.add_argument("--version", required=True, choices=list(SUPPORTED_VERSIONS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["pilot", "production"],
        default="production",
        help="Pilot checkpoints stay isolated under checkpoints/pilot/.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--device", default=None, help="Override training device (auto|cpu|cuda|cuda:0)."
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Override maximum epochs.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt.")
    parser.add_argument(
        "--restart", action="store_true", help="Discard prior checkpoints and restart."
    )
    parser.add_argument(
        "--tensorboard", action="store_true", help="Enable optional TensorBoard logs."
    )
    parser.add_argument(
        "--validate-checkpoint",
        action="store_true",
        help="Validate existing best_model.pt without training.",
    )
    args = parser.parse_args()

    configure_logging()

    if args.validate_checkpoint:
        ckpt_dir = resolve_checkpoint_dir(args.arch, args.version, args.seed, mode=args.mode)
        payload = load_verified_checkpoint(
            ckpt_dir / "best_model.pt",
            expected_architecture=args.arch,
            expected_version=args.version.upper(),
            expected_seed=args.seed,
        )
        print(
            f"Checkpoint valid: {ckpt_dir / 'best_model.pt'} | "
            f"best_epoch={payload.get('best_epoch')} | "
            f"best_val_mixed_mae={payload.get('best_val_mixed_mae'):.4f}"
        )
        return 0

    overrides: dict[str, Any] = {}
    training_ov: dict[str, Any] = {}
    if args.device is not None:
        training_ov["device"] = args.device
    if args.max_epochs is not None:
        training_ov["max_epochs"] = args.max_epochs
    if training_ov:
        overrides["training"] = training_ov

    res = train_single_experiment(
        architecture=args.arch,
        version=args.version,
        seed=args.seed,
        mode=args.mode,
        config_path=args.config,
        config_overrides=overrides or None,
        resume=args.resume,
        restart=args.restart,
        enable_tensorboard=args.tensorboard,
    )
    m = res["manifest"]
    print(
        f"Run {m.run_id} | status={m.status} | skipped={res['skipped_already_completed']} | "
        f"epochs={m.completed_epochs} | best_epoch={m.best_epoch} | "
        f"best_val_mixed_mae={m.best_val_mixed_mae} | device={m.device_resolved} | "
        f"runtime={m.total_runtime_sec}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
