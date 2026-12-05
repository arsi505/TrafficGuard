"""CLI entrypoint for training/evaluating conventional baselines (Persistence, Seasonal, XGBoost)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficguard.evaluation.baselines import run_baseline_suite
from trafficguard.utils.config import configure_logging


def main() -> int:
    """CLI entrypoint for conventional baselines."""
    parser = argparse.ArgumentParser(
        description="Run TrafficGuard conventional baselines (train/val)."
    )
    parser.add_argument(
        "--baseline",
        choices=["all", "persistence", "seasonal", "xgboost_standard", "xgboost_robust"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["pilot", "production"], default="pilot")
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Optional override (e.g., 30 for D6 pilot).",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    configure_logging()
    res = run_baseline_suite(
        baseline=args.baseline,
        seed=args.seed,
        mode=args.mode,
        n_estimators=args.n_estimators,
        config_path=args.config,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
