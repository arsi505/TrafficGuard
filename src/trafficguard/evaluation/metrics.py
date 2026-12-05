"""Forecasting accuracy and robustness degradation metrics in original vehicles/hour units."""

from __future__ import annotations

from typing import Any

import numpy as np


def validate_predictions_and_targets(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching shapes and finiteness, returning 1D float64 arrays."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.ndim > 2 or yp.ndim > 2:
        raise ValueError(f"Expected 1D or (N, 1) arrays; got y_true={yt.shape}, y_pred={yp.shape}.")
    if yt.ndim == 2 and yt.shape[1] != 1:
        raise ValueError(f"y_true second dimension must be 1; got {yt.shape}.")
    if yp.ndim == 2 and yp.shape[1] != 1:
        raise ValueError(f"y_pred second dimension must be 1; got {yp.shape}.")

    yt_1d = yt.reshape(-1)
    yp_1d = yp.reshape(-1)
    if yt_1d.shape != yp_1d.shape or len(yt_1d) == 0:
        raise ValueError(
            f"Prediction/target length mismatch or empty input: y_true={yt.shape}, y_pred={yp.shape}."
        )
    if not np.isfinite(yt_1d).all():
        raise ValueError("y_true contains NaN or infinite values.")
    if not np.isfinite(yp_1d).all():
        raise ValueError("y_pred contains NaN or infinite values.")
    return yt_1d, yp_1d


def compute_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, Any]:
    """Compute MAE, RMSE, MSE, signed mean error, and negative prediction diagnostics."""
    yt, yp = validate_predictions_and_targets(y_true, y_pred)
    err = yp - yt  # predicted - actual
    abs_err = np.abs(err)
    sq_err = err**2
    neg_count = int((yp < 0.0).sum())
    n = int(len(yt))

    return {
        "sample_count": n,
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(sq_err))),
        "mse_squared_units": float(np.mean(sq_err)),
        "signed_mean_error": float(np.mean(err)),
        "negative_prediction_count": neg_count,
        "negative_prediction_pct": float(neg_count / n * 100.0),
    }


def compute_relative_robustness_degradation(
    scenario_mae: float,
    clean_mae: float,
) -> float | None:
    """Compute 100 * (scenario_mae - clean_mae) / clean_mae, returning None if clean_mae == 0."""
    if not np.isfinite(scenario_mae) or not np.isfinite(clean_mae):
        raise ValueError("scenario_mae and clean_mae must be finite.")
    if clean_mae == 0.0:
        return None
    return float(100.0 * (scenario_mae - clean_mae) / clean_mae)


def compute_worst_case_mae(scenario_maes: dict[str, float]) -> dict[str, Any]:
    """Return the maximum MAE and scenario identifier across a scenario mapping."""
    if not scenario_maes:
        raise ValueError("scenario_maes mapping cannot be empty.")
    worst_sid = max(scenario_maes, key=lambda sid: scenario_maes[sid])
    return {
        "worst_scenario_id": worst_sid,
        "worst_mae": float(scenario_maes[worst_sid]),
    }


class MetricAccumulator:
    """Sample-weighted float64 accumulator across uneven mini-batches."""

    def __init__(self) -> None:
        self.total_samples: int = 0
        self.sum_norm_sq_err: float = 0.0
        self.sum_abs_err: float = 0.0
        self.sum_sq_err: float = 0.0
        self.sum_signed_err: float = 0.0
        self.neg_pred_count: int = 0

    def update(
        self,
        y_true_norm: np.ndarray,
        y_pred_norm: np.ndarray,
        y_true_raw: np.ndarray,
        y_pred_raw: np.ndarray,
    ) -> None:
        """Accumulate sample-weighted normalized and raw-unit errors."""
        ytn, ypn = validate_predictions_and_targets(y_true_norm, y_pred_norm)
        ytr, ypr = validate_predictions_and_targets(y_true_raw, y_pred_raw)
        if len(ytn) != len(ytr):
            raise ValueError("Normalized and raw batch sizes do not match.")

        diff_raw = ypr - ytr
        self.total_samples += len(ytr)
        self.sum_norm_sq_err += float(np.sum((ypn - ytn) ** 2))
        self.sum_abs_err += float(np.sum(np.abs(diff_raw)))
        self.sum_sq_err += float(np.sum(diff_raw**2))
        self.sum_signed_err += float(np.sum(diff_raw))
        self.neg_pred_count += int((ypr < 0.0).sum())

    def compute(self) -> dict[str, Any]:
        """Finalize aggregate metrics using exact sample count."""
        if self.total_samples == 0:
            raise ValueError("Cannot compute metrics with zero accumulated samples.")
        n = float(self.total_samples)
        return {
            "sample_count": self.total_samples,
            "normalized_mse": float(self.sum_norm_sq_err / n),
            "mae": float(self.sum_abs_err / n),
            "rmse": float(np.sqrt(self.sum_sq_err / n)),
            "signed_mean_error": float(self.sum_signed_err / n),
            "negative_prediction_count": self.neg_pred_count,
            "negative_prediction_pct": float(self.neg_pred_count / n * 100.0),
        }
