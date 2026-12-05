"""CLI entrypoint to lock protocol and run all 36 production neural runs + 8 baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficguard.evaluation.experiment_runner import (
    freeze_experiment_protocol_lock,
    run_production_training_grid,
)
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Execute sequential production training grid for TrafficGuard Phase D7."""
    parser = argparse.ArgumentParser(
        description="Run TrafficGuard Phase D7 production training grid (36 neural + 8 baselines)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--lock-only", action="store_true", help="Freeze protocol lock and exit.")
    parser.add_argument("--no-resume", action="store_true", help="Disable auto-resume behavior.")
    parser.add_argument(
        "--restart", action="store_true", help="Force clean restart of selected runs."
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Optional override: auto|cpu|cuda:0."
    )
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=None,
        help="Optional subset of run_ids to execute.",
    )
    parser.add_argument("--neural-only", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()

    configure_logging()
    if args.lock_only:
        lock = freeze_experiment_protocol_lock(config_path=args.config)
        print(
            json.dumps(
                {
                    "status": "locked",
                    "preprocessing_fingerprint": lock["preprocessing_fingerprint"],
                    "validation_protocol_fingerprint": lock["validation_protocol_fingerprint"],
                    "expected_counts": lock["expected_counts"],
                },
                indent=2,
            )
        )
        return 0

    summary = run_production_training_grid(
        config_path=args.config,
        resume=not args.no_resume,
        restart=args.restart,
        device_override=args.device,
        filter_run_ids=args.run_ids,
        neural_only=args.neural_only,
        baselines_only=args.baselines_only,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
