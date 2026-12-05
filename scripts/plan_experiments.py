"""CLI experiment planner and status inspector for the D7 experiment grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficguard.training.experiment import (
    RunManifest,
    generate_experiment_registry,
    resolve_checkpoint_dir,
)
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path


def main() -> int:
    """Generate or inspect the 36-neural + 8-baseline experiment registry."""
    parser = argparse.ArgumentParser(description="Plan and inspect TrafficGuard experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan summary without writing."
    )
    parser.add_argument("--status", action="store_true", help="Inspect production run statuses.")
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    out_path = resolve_project_path(cfg["paths"]["metrics"]) / "experiment_registry.json"

    registry = generate_experiment_registry(
        config_path=args.config,
        output_path=None if args.dry_run else out_path,
    )
    counts = registry["counts"]
    print(
        f"Neural runs: {counts['neural_runs']} | Baseline definitions: {counts['baseline_definitions']} | "
        f"Scenarios: {counts['total_scenarios']} ({counts['primary_scenarios']} primary + "
        f"{counts['held_out_scenarios']} held-out)"
    )
    print(
        f"Planned D7 evaluations -> Neural: {counts['neural_total_evaluations']} "
        f"({counts['neural_primary_evaluations']} primary + {counts['neural_held_out_evaluations']} held-out) | "
        f"Baselines: {counts['baseline_total_evaluations']}"
    )

    if args.status:
        status_counts: dict[str, int] = {}
        for run in registry["neural_runs"]:
            ckpt_dir = resolve_checkpoint_dir(
                run["architecture"], run["version"], run["seed"], mode="production"
            )
            mf_path = ckpt_dir / "run_manifest.json"
            st = RunManifest.load(mf_path).status if mf_path.is_file() else "pending"
            status_counts[st] = status_counts.get(st, 0) + 1
        print(f"Production run status breakdown: {json.dumps(status_counts)}")

    if not args.dry_run:
        print(f"Registry written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
