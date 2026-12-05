"""CLI verification, benchmarking, and visualization script for Phase D4."""

from __future__ import annotations

import argparse
from pathlib import Path

from trafficguard.robustness.verification import run_full_robustness_verification
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Verify D4 outage simulation, fairness invariants, throughput, and plots."""
    parser = argparse.ArgumentParser(description="Verify TrafficGuard D4 robustness pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating robustness visualizations.",
    )
    args = parser.parse_args()

    configure_logging()
    results = run_full_robustness_verification(
        config_path=args.config,
        generate_plots=not args.no_plots,
    )
    ver = results["verification"]
    emp = ver["empirical_training_distribution"]
    bench = results["benchmark"]

    print(f"Source SHA-256:            {ver['source_dataset_sha256']}")
    print(f"Preprocessing fingerprint: {ver['preprocessing_fingerprint']}")
    print(
        f"Scenarios registered:      {ver['scenario_counts']['total']} "
        f"({ver['scenario_counts']['principal']} principal + {ver['scenario_counts']['held_out']} held-out)"
    )
    print(f"Fairness/parity passed:    {ver['fairness_and_parity']['all_checks_passed']}")
    print(
        f"Empirical train clean:     {emp['observed_clean_count']}/{emp['sample_count']} "
        f"({emp['observed_clean_proportion']:.4f}, expected {emp['expected_clean_probability']})"
    )
    print(f"Held-out selected count:   {emp['held_out_selected_count']}")
    print(
        f"Benchmark RSS: {bench['process_rss_mb']} MB | "
        f"CUDA batch transfer OK: {bench['cuda_batch_transfer_ok']}"
    )
    for name, info in bench["benchmarks"].items():
        print(
            f"  {name}: gen={info['dataset_generation_seconds']}s, "
            f"iter={info['dataloader_iteration_seconds']}s, "
            f"rate={info['samples_per_second_end_to_end']} samples/s, "
            f"batch={info['first_batch_shape']}"
        )
    print(f"Figures generated:         {len(ver['figures_generated'])}")
    return 0 if ver["fairness_and_parity"]["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
