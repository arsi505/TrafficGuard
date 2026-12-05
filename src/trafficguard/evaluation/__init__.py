"""TrafficGuard evaluation metrics, inference helpers, and conventional baselines."""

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

__all__ = [
    "MetricAccumulator",
    "PersistenceBaseline",
    "SeasonalAverageBaseline",
    "XGBoostTrafficBaseline",
    "compute_regression_metrics",
    "compute_relative_robustness_degradation",
    "compute_worst_case_mae",
    "flatten_windows_for_xgboost",
    "predict_pytorch_model",
    "validate_predictions_and_targets",
]
