"""CLI entrypoint to compute D7 statistical aggregations, ablations, benchmarks, and findings."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from trafficguard.evaluation.ablation import compute_ablation_analysis
from trafficguard.evaluation.aggregation import (
    aggregate_macro_conditions,
    aggregate_test_metrics,
    summarize_run_macro_conditions,
)
from trafficguard.evaluation.robustness_analysis import (
    compute_baseline_comparison_table,
    compute_held_out_generalization_analysis,
    compute_outage_position_analysis,
    compute_robustness_degradation_table,
    compute_severity_analysis,
)
from trafficguard.evaluation.statistical_analysis import (
    benchmark_finalized_models,
    compute_temporal_error_analysis,
)
from trafficguard.models.factory import build_model
from trafficguard.models.inspection import count_parameters
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path


def run_analysis_pipeline(
    config_path: str | Path = "configs/default.yaml",
    skip_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute complete D7 statistical aggregation, ablation, error, and benchmark suite."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    per_run_df = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    prod_df = pd.read_csv(metrics_dir / "production_training_summary.csv")
    val_selection = json.loads(
        (metrics_dir / "validation_model_selection.json").read_text(encoding="utf-8")
    )

    # Exact parameter counts per neural (architecture, version).
    param_counts: dict[tuple[str, str], int] = {}
    for arch in ("cnn", "lstm", "cnn_lstm"):
        for ver in ("V1", "V2", "V3", "V4"):
            m = build_model(arch, ver, config=cfg)
            param_counts[(arch, ver)] = int(count_parameters(m)["total_parameters"])

    agg_df = aggregate_test_metrics(per_run_df)
    agg_df.to_csv(metrics_dir / "test_metrics_aggregated.csv", index=False)

    macro_runs = summarize_run_macro_conditions(per_run_df)
    macro_agg = aggregate_macro_conditions(macro_runs)
    macro_agg.to_csv(metrics_dir / "test_macro_summary.csv", index=False)

    degrad_df = compute_robustness_degradation_table(per_run_df)
    degrad_df.to_csv(metrics_dir / "robustness_degradation.csv", index=False)

    pos_df = compute_outage_position_analysis(per_run_df)
    pos_df.to_csv(metrics_dir / "outage_position_analysis.csv", index=False)

    sev_df = compute_severity_analysis(per_run_df)
    sev_df.to_csv(metrics_dir / "severity_analysis.csv", index=False)

    held_df = compute_held_out_generalization_analysis(per_run_df)
    held_df.to_csv(metrics_dir / "held_out_generalization.csv", index=False)

    ablation_df = compute_ablation_analysis(per_run_df)
    ablation_df.to_csv(metrics_dir / "ablation_results.csv", index=False)

    baseline_df = compute_baseline_comparison_table(per_run_df, prod_df, param_counts)
    baseline_df.to_csv(metrics_dir / "baseline_comparison.csv", index=False)

    error_df, stats_summary = compute_temporal_error_analysis(
        per_run_df=per_run_df, macro_runs=macro_runs, config_path=config_path
    )
    error_df.to_csv(metrics_dir / "error_analysis.csv", index=False)

    bench_path = metrics_dir / "trained_model_benchmark.csv"
    if not skip_benchmark:
        bench_df = benchmark_finalized_models(config_path=config_path)
        bench_df.to_csv(bench_path, index=False)
    elif bench_path.is_file():
        bench_df = pd.read_csv(bench_path)
    else:
        bench_df = pd.DataFrame()

    # Summarize structured research findings strictly from computed tables.
    v4_families = baseline_df[
        (baseline_df["model_kind"] == "neural") & (baseline_df["version"] == "V4")
    ]
    v1_families = baseline_df[
        (baseline_df["model_kind"] == "neural") & (baseline_df["version"] == "V1")
    ]
    best_test_overall = baseline_df.iloc[0].to_dict()
    val_selected_family = val_selection["selected_family"]

    findings = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "provenance": "Computed directly from actual Phase D7 test evaluations and production checkpoints.",
        "validation_selected_family_pre_test": val_selected_family,
        "best_overall_test_family": {
            "architecture": str(best_test_overall["architecture"]),
            "version": str(best_test_overall["version"]),
            "all_21_mae_mean": float(best_test_overall["all_21_mae_mean_mean"]),
            "all_21_mae_std": float(best_test_overall["all_21_mae_mean_std"]),
            "primary_outage_mae_mean": float(best_test_overall["primary_outage_mae_mean_mean"]),
            "held_out_mae_mean": float(best_test_overall["held_out_mae_mean_mean"]),
            "clean_mae_mean": float(best_test_overall["clean_mae_mean"]),
        },
        "validation_selection_matches_best_overall_test": (
            str(val_selected_family["architecture"]) == str(best_test_overall["architecture"])
            and str(val_selected_family["version"]) == str(best_test_overall["version"])
        ),
        "v4_family_summary": v4_families.to_dict(orient="records"),
        "v1_family_summary": v1_families.to_dict(orient="records"),
        "ablation_v1_to_v4_primary_outages": ablation_df[
            (ablation_df["slice"] == "primary_outages") & (ablation_df["transition"] == "V1_to_V4")
        ].to_dict(orient="records"),
        "ablation_v3_to_v4_primary_outages": ablation_df[
            (ablation_df["slice"] == "primary_outages") & (ablation_df["transition"] == "V3_to_V4")
        ].to_dict(orient="records"),
        "statistical_comparisons": stats_summary,
        "benchmark_summary": bench_df.to_dict(orient="records"),
    }
    findings_path = metrics_dir / "research_findings.json"
    findings_path.write_text(json.dumps(findings, indent=2), encoding="utf-8")
    return {
        "findings_path": str(findings_path),
        "aggregated_rows": int(len(agg_df)),
        "ablation_rows": int(len(ablation_df)),
        "benchmark_rows": int(len(bench_df)),
    }


def main() -> int:
    """CLI entrypoint for Phase D7 statistical analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze Phase D7 TrafficGuard experiment results."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    configure_logging()
    res = run_analysis_pipeline(config_path=args.config, skip_benchmark=args.skip_benchmark)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
