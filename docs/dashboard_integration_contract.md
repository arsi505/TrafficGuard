# TrafficGuard Dashboard Integration Contract (Phase D8 Preparation)

This contract defines the verified D7 artifacts consumed by the upcoming interactive Streamlit research dashboard (`dashboard/` in Phase D8). No application UI code is implemented in Phase D7.

---

## 1. Metrics & Structured Summary Artifacts (`results/metrics/`)

- **Experiment Protocol & Provenance:** `experiment_protocol_lock.json`, `validation_model_selection.json`, `experiment_verification.json`, `research_findings.json`
- **Training & Validation Trajectories:** `production_training_summary.csv`, `experiment_execution_manifest.json`, plus per-run `checkpoints/production/<arch>/<version>/seed_<seed>/history.csv`
- **Test Evaluation & Aggregations:**
  - `test_metrics_per_run.csv` (`924` rows: `36` neural + `8` baseline runs × `21` scenarios)
  - `test_metrics_aggregated.csv` (`336` rows, mean ± `ddof=1` SD across seeds)
  - `test_macro_summary.csv` (Clean, Primary Outages, Held-Out Two-Burst, Worst-Case, All-21)
  - `robustness_degradation.csv`, `outage_position_analysis.csv`, `severity_analysis.csv`, `held_out_generalization.csv`, `ablation_results.csv`, `baseline_comparison.csv`, `error_analysis.csv`, `trained_model_benchmark.csv`

---

## 2. Saved Predictions & Live Simulation Readers (`results/predictions/`)

All stored prediction files use compressed pickle-free `.npz` (`allow_pickle=False`) indexed by `results/metrics/prediction_manifest.json`:

- **Shared Test Context:** `load_test_shared_context()` (`trafficguard.evaluation.result_store`) -> returns `sample_ids (7662,)`, `target_timestamps (7662,)`, `y_true_raw (7662,)`, `y_true_norm (7662,)`.
- **Per-Run Scenario Predictions:** `load_run_predictions(run_id, scenario_id=...)` -> returns `float64 (7662,)` or `(21, 7662)` vehicles/hour predictions matching `y_true_raw`.
- **Live Outage Simulator Hook:** For interactive custom-window outage stress testing in D8, reuse `TrafficGuardRobustDataset` + `simulate_window` + `load_verified_checkpoint` / `build_model_from_metadata` directly from `src/trafficguard/`.

---

## 3. Pre-Rendered Research Figure Index (`results/figures/experiments/`)

- `results/metrics/figure_manifest.json` lists all `12` D7 publication figures (`A1`..`H1`) with `figure_id`, `group`, `title`, `png_path`, `svg_path`, and `caption`.
