"""CLI script to generate D2 exploratory data analysis charts and aggregated tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from trafficguard.data.eda import generate_eda_artifacts
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Generate publication-quality EDA plots and underlying CSV summaries."""
    parser = argparse.ArgumentParser(description="Generate TrafficGuard D2 EDA visualizations.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    args = parser.parse_args()

    configure_logging()
    outputs = generate_eda_artifacts(config_path=args.config)
    print(f"Consolidated rows analyzed: {outputs['consolidated_row_count']}")
    print(
        f"Excluded conflicting timestamp groups: {outputs['excluded_conflicting_timestamp_groups']} "
        f"({outputs['excluded_conflicting_rows']} rows)"
    )
    print(f"Generated {len(outputs['figures'])} EDA figures under results/figures/eda/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
