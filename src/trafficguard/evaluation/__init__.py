"""TrafficGuard evaluation metrics, inference helpers, baselines, and D7 analysis."""

from trafficguard.evaluation.ablation import compute_ablation_analysis
from trafficguard.evaluation.aggregation import (
    aggregate_macro_conditions,
    aggregate_test_metrics,
    summarize_run_macro_conditions,
)
from trafficguard.evaluation.baselines import (
    PersistenceBaseline,
    SeasonalAverageBaseline,
    XGBoostTrafficBaseline,
    flatten_windows_for_xgboost,
)
from trafficguard.evaluation.metrics import (
    MetricAccumulator,
    compute_regression_metrics,
    compute_relative_robustness_degradation,
    compute_worst_case_mae,
    validate_predictions_and_targets,
)
from trafficguard.evaluation.prediction import predict_pytorch_model
from trafficguard.evaluation.result_store import load_run_predictions, load_test_shared_context
from trafficguard.evaluation.robustness_analysis import (
    compute_baseline_comparison_table,
    compute_held_out_generalization_analysis,
    compute_outage_position_analysis,
    compute_robustness_degradation_table,
    compute_severity_analysis,
)

__all__ = [
    "MetricAccumulator",
    "PersistenceBaseline",
    "SeasonalAverageBaseline",
    "XGBoostTrafficBaseline",
    "aggregate_macro_conditions",
    "aggregate_test_metrics",
    "compute_ablation_analysis",
    "compute_baseline_comparison_table",
    "compute_held_out_generalization_analysis",
    "compute_outage_position_analysis",
    "compute_regression_metrics",
    "compute_relative_robustness_degradation",
    "compute_robustness_degradation_table",
    "compute_severity_analysis",
    "compute_worst_case_mae",
    "flatten_windows_for_xgboost",
    "load_run_predictions",
    "load_test_shared_context",
    "predict_pytorch_model",
    "summarize_run_macro_conditions",
    "validate_predictions_and_targets",
]
