"""CLI script to execute the independent D2 dataset audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from trafficguard.data.audit import run_dataset_audit
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Run schema validation, data-quality audit, and feasibility assessment."""
    parser = argparse.ArgumentParser(description="Run independent TrafficGuard dataset audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    args = parser.parse_args()

    configure_logging()
    report = run_dataset_audit(config_path=args.config, write_outputs=True)

    dims = report["dimensions"]
    dups = report["duplicates_and_conflicts"]
    cont = report["temporal_continuity"]["all_valid_unique_timestamps"]
    print(f"Source SHA-256: {report['dataset_metadata']['source_sha256']}")
    print(f"Raw rows: {dims['raw_row_count']} | Columns: {dims['column_count']}")
    print(f"Date range: {dims['earliest_valid_timestamp']} -> {dims['latest_valid_timestamp']}")
    print(
        f"Exact dup excess: {dups['exact_duplicate_excess_rows']} | "
        f"Unique valid timestamps: {dups['unique_valid_timestamps']} | "
        f"Conflicting groups: {dups['conflicting_traffic_groups']}"
    )
    print(
        f"Expected hourly grid: {cont['expected_nominal_hourly_timestamps']} | "
        f"Absent hours: {cont['absent_hourly_timestamps']} ({cont['missing_hour_pct']:.2f}%)"
    )
    for wf in report["forecasting_window_feasibility"]:
        print(
            f"Window L={wf['window_length_hours']}h -> valid_samples={wf['valid_samples']} "
            f"(rejected_discontinuity={wf['rejected_due_to_discontinuity']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
