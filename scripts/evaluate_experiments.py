"""CLI entrypoint to evaluate all 924 production (run, test scenario) combinations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficguard.evaluation.evaluator import evaluate_all_production_experiments
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Execute unified final test-set evaluation across all 924 combinations."""
    parser = argparse.ArgumentParser(
        description="Evaluate all 36 neural runs + 8 baselines across all 21 test scenarios."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--device", type=str, default=None, help="Optional override: auto|cpu|cuda:0."
    )
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    configure_logging()
    res = evaluate_all_production_experiments(
        config_path=args.config,
        device_override=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
