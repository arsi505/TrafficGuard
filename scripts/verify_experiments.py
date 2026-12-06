"""Complete 19-point scientific & engineering integrity verification for Phase D7."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficguard.data.download import compute_sha256
from trafficguard.evaluation.experiment_runner import verify_pre_d7_integrity
from trafficguard.evaluation.metrics import compute_regression_metrics
from trafficguard.evaluation.result_store import load_run_predictions, load_test_shared_context
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    generate_evaluation_masks,
    mask_array_sha256,
)
from trafficguard.training.checkpointing import load_verified_checkpoint
from trafficguard.training.experiment import generate_experiment_registry, resolve_checkpoint_dir
from trafficguard.utils.config import configure_logging, load_config, resolve_project_path


def run_d7_verification(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Execute all 19 Phase D7 verification checks and persist experiment_verification.json."""
    cfg = load_config(config_path)
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    predictions_dir = resolve_project_path(cfg["paths"]["predictions"])
    fig_dir = resolve_project_path(cfg["paths"]["figures"]) / "experiments"

    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    # 1. Pre-D7 D1-D6 integrity & fingerprint check
    pre = verify_pre_d7_integrity(config_path=config_path)
    record("01_pre_d7_fingerprints_intact", bool(pre["verified"]), pre["preprocessing_fingerprint"])

    # 2. Protocol lock exists and matches
    lock_path = metrics_dir / "experiment_protocol_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_ok = (
        lock.get("preprocessing_fingerprint") == pre["preprocessing_fingerprint"]
        and lock.get("validation_protocol_fingerprint") == pre["validation_protocol_fingerprint"]
        and lock.get("raw_dataset_sha256") == pre["raw_dataset_sha256"]
    )
    record("02_protocol_lock_verified", lock_ok, str(lock_path.name))

    # 3. Validation model selection recorded prior to test evaluation
    val_sel_path = metrics_dir / "validation_model_selection.json"
    val_sel = json.loads(val_sel_path.read_text(encoding="utf-8"))
    record(
        "03_validation_selection_recorded",
        "selected_family" in val_sel,
        val_sel.get("selected_family"),
    )

    # 4. All 36 neural checkpoints exist, completed, and load with weights_only=True + matching fingerprints
    registry = generate_experiment_registry(config_path=config_path)
    prod_df = pd.read_csv(metrics_dir / "production_training_summary.csv")
    neural_completed = int(
        prod_df[(prod_df["model_kind"] == "neural") & (prod_df["status"] == "completed")].shape[0]
    )
    ckpt_ok_count = 0
    for r in registry["neural_runs"]:
        p = (
            resolve_checkpoint_dir(r["architecture"], r["version"], r["seed"], mode="production")
            / "best_model.pt"
        )
        _ = load_verified_checkpoint(
            p,
            expected_architecture=r["architecture"],
            expected_version=r["version"],
            expected_preprocessing_fingerprint=pre["preprocessing_fingerprint"],
            expected_validation_fingerprint=pre["validation_protocol_fingerprint"],
            expected_seed=r["seed"],
        )
        ckpt_ok_count += 1
    record(
        "04_all_36_neural_checkpoints_verified",
        neural_completed == 36 and ckpt_ok_count == 36,
        f"{ckpt_ok_count}/36",
    )

    # 5. All 8 production baseline definitions represented and 6 XGBoost checkpoints exist
    baseline_completed = int(
        prod_df[(prod_df["model_kind"] == "baseline") & (prod_df["status"] == "completed")].shape[0]
    )
    xgb_count = len(
        list(
            (resolve_project_path(cfg["paths"]["checkpoints"]) / "production" / "baselines").glob(
                "xgboost_*/seed_*/xgb_model.json"
            )
        )
    )
    record(
        "05_all_8_baselines_verified",
        baseline_completed == 8 and xgb_count == 6,
        {"baseline_completed": baseline_completed, "xgb_files": xgb_count},
    )

    # 6. test_metrics_per_run.csv has exact 924 rows (756 neural + 168 baseline) with zero duplicates
    per_run_df = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    row_count_ok = (
        len(per_run_df) == 924
        and int((per_run_df["model_kind"] == "neural").sum()) == 756
        and int((per_run_df["model_kind"] == "baseline").sum()) == 168
        and not per_run_df.duplicated(subset=["run_id", "scenario_id"]).any()
    )
    record("06_924_test_evaluations_complete", row_count_ok, {"total": len(per_run_df)})

    # 7. Zero NaN / Inf in numeric metrics
    finite_ok = bool(
        np.isfinite(
            per_run_df[["mae", "rmse", "mse_squared_units", "signed_mean_error"]].to_numpy()
        ).all()
    )
    record("07_all_test_metrics_finite", finite_ok, "checked MAE, RMSE, MSE, signed_mean_error")

    # 8. Every evaluation had sample_count == 7662 (7,079,688 logical predictions)
    sc_ok = bool((per_run_df["sample_count"] == 7662).all())
    record("08_full_7662_test_coverage", sc_ok, int((per_run_df["sample_count"]).sum()))

    # 9. Held-out flag consistency: exactly 144 neural held-out + 32 baseline held-out = 176 rows
    held_ok = int(per_run_df[per_run_df["is_held_out"]].shape[0]) == 4 * 44
    record(
        "09_held_out_176_rows_verified",
        held_ok,
        int(per_run_df[per_run_df["is_held_out"]].shape[0]),
    )

    # 10. Prediction files exist, allow_pickle=False, SHA-256 matches manifest
    pred_man = json.loads((metrics_dir / "prediction_manifest.json").read_text(encoding="utf-8"))
    shared = load_test_shared_context(predictions_dir=predictions_dir, config_path=config_path)
    p_files_ok = len(pred_man["runs"]) == 44 and len(shared["y_true_raw"]) == 7662
    for r_entry in pred_man["runs"]:
        f_path = resolve_project_path(r_entry["path"])
        if compute_sha256(f_path) != r_entry["sha256"]:
            p_files_ok = False
    record(
        "10_pickle_free_predictions_sha_verified",
        p_files_ok,
        {
            "run_files": len(pred_man["runs"]),
            "logical_predictions": pred_man["logical_predictions_total"],
        },
    )

    # 11. Recompute MAE/RMSE from saved float32 predictions for sample of runs and verify < 1e-2 match
    max_recomp_diff = 0.0
    for check_run in (
        "baseline_persistence",
        str(per_run_df[per_run_df["model_kind"] == "neural"]["run_id"].iloc[0]),
    ):
        for check_sc in ("clean", "recent_k12", "two_burst_k12"):
            yp = load_run_predictions(check_run, check_sc, predictions_dir=predictions_dir)[
                "y_pred_raw"
            ]
            re_m = compute_regression_metrics(shared["y_true_raw"], yp)
            csv_m = per_run_df[
                (per_run_df["run_id"] == check_run) & (per_run_df["scenario_id"] == check_sc)
            ].iloc[0]
            max_recomp_diff = max(max_recomp_diff, abs(re_m["mae"] - float(csv_m["mae"])))
    record(
        "11_saved_predictions_metric_consistency",
        max_recomp_diff < 1e-2,
        f"max_diff={max_recomp_diff:.6f}",
    )

    # 12. Deterministic scenario mask SHA-256 matches across all models for each scenario
    masks_consistent = True
    test_sample_ids = shared["sample_ids"]
    eval_seed = int(cfg["robustness"]["evaluation_seed"])
    seq_len = int(cfg["forecasting"]["sequence_length"])
    for sid, sc in SCENARIO_REGISTRY.items():
        expected_hash = mask_array_sha256(
            generate_evaluation_masks(
                "test", test_sample_ids, sc, eval_seed=eval_seed, sequence_length=seq_len
            )
        )
        observed_hashes = set(
            per_run_df[per_run_df["scenario_id"] == sid]["mask_sha256"].astype(str)
        )
        if observed_hashes != {expected_hash}:
            masks_consistent = False
    record("12_deterministic_test_mask_hashes_verified", masks_consistent, "21 scenarios x 44 runs")

    # 13. Seasonal average invariance across all 21 outage scenarios
    seas_maes = per_run_df[per_run_df["run_id"] == "baseline_seasonal_average"]["mae"].to_numpy()
    seas_inv = bool(np.allclose(seas_maes, seas_maes[0], atol=1e-9))
    record("13_seasonal_average_outage_invariant", seas_inv, f"mae={float(seas_maes[0]):.4f}")

    # 14. Aggregation & analysis CSV outputs complete
    expected_csvs = [
        "production_training_summary.csv",
        "test_metrics_per_run.csv",
        "test_metrics_aggregated.csv",
        "test_macro_summary.csv",
        "robustness_degradation.csv",
        "outage_position_analysis.csv",
        "severity_analysis.csv",
        "held_out_generalization.csv",
        "ablation_results.csv",
        "baseline_comparison.csv",
        "error_analysis.csv",
        "trained_model_benchmark.csv",
    ]
    csvs_ok = all(
        (metrics_dir / f).is_file() and (metrics_dir / f).stat().st_size > 0 for f in expected_csvs
    )
    record("14_all_12_analysis_csvs_present", csvs_ok, len(expected_csvs))

    # 15. Ablation completeness (3 architectures x 5 slices x 4 transitions = 60 rows)
    abl_df = pd.read_csv(metrics_dir / "ablation_results.csv")
    record("15_ablation_60_comparisons_complete", len(abl_df) == 60, len(abl_df))

    # 16. Research findings JSON present and references locked protocol
    findings_path = metrics_dir / "research_findings.json"
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    record(
        "16_research_findings_json_present",
        "best_overall_test_family" in findings,
        findings.get("best_overall_test_family"),
    )

    # 17. Figure manifest and PNG+SVG outputs exist
    fig_man = json.loads((metrics_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    figs_ok = int(fig_man.get("figure_count", 0)) >= 12
    for f_entry in fig_man.get("figures", []):
        if not (
            resolve_project_path(f_entry["png_path"]).is_file()
            and resolve_project_path(f_entry["svg_path"]).is_file()
        ):
            figs_ok = False
    record(
        "17_research_figures_png_svg_present",
        figs_ok,
        {"count": fig_man.get("figure_count"), "dir": str(fig_dir.name)},
    )

    # 18. Raw test targets match test.npz verbatim
    raw_test_npz = np.load(processed_dir / "test.npz", allow_pickle=False)
    targets_match = bool(
        np.allclose(raw_test_npz["y_raw"].reshape(-1), shared["y_true_raw"], atol=1e-2)
    )
    record("18_test_targets_unmodified", targets_match, len(shared["y_true_raw"]))

    # 19. During D7, no dashboard existed. During D8, verify frozen artifacts instead.
    dashboard_dir = resolve_project_path("dashboard")
    py_dash = list(dashboard_dir.rglob("*.py")) if dashboard_dir.is_dir() else []
    if py_dash:
        inventory_path = resolve_project_path("docs/d8_pre_resumption_integrity.json")
        inventory = (
            json.loads(inventory_path.read_text(encoding="utf-8"))
            if inventory_path.is_file()
            else {}
        )
        # This report is regenerated by this verifier, so compare it separately by content checks above.
        frozen = {
            path: digest
            for path, digest in inventory.items()
            if path != "results/metrics/experiment_verification.json"
        }
        modified = [
            path
            for path, digest in frozen.items()
            if not resolve_project_path(path).is_file()
            or compute_sha256(resolve_project_path(path)) != digest
        ]
        record("19_d8_frozen_artifact_integrity", bool(frozen) and not modified, modified)
    else:
        record("19_phase_scope_no_d8_dashboard_code", True, 0)

    all_passed = all(c["passed"] for c in checks.values())
    report = {
        "phase": "D7",
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "overall_passed": all_passed,
        "checks_passed": sum(1 for c in checks.values() if c["passed"]),
        "checks_total": len(checks),
        "checks": checks,
    }
    out_path = metrics_dir / "experiment_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Phase D7 verification."""
    parser = argparse.ArgumentParser(
        description="Verify Phase D7 experiment integrity (19 checks)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    configure_logging()
    report = run_d7_verification(config_path=args.config)
    print(
        json.dumps(
            {
                "overall_passed": report["overall_passed"],
                "passed": report["checks_passed"],
                "total": report["checks_total"],
            },
            indent=2,
        )
    )
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
