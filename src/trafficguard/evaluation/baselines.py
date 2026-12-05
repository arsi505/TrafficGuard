"""Conventional forecasting baselines: Persistence, Seasonal Average, and XGBoost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset
from trafficguard.utils.config import load_config


class PersistenceBaseline:
    """Predict next-hour traffic using the latest genuinely available observation in the window."""

    def predict(
        self,
        corrupted_traffic_matrix: np.ndarray,
        observation_masks: np.ndarray,
        target_timestamps: np.ndarray | None = None,
        fallback_lookup: HistoricalFallbackLookup | None = None,
    ) -> np.ndarray:
        """Predict (N,) vehicles/hour strictly from mask == 1 slots without hidden-value access."""
        corr = np.asarray(corrupted_traffic_matrix, dtype=np.float64)
        masks = np.asarray(observation_masks, dtype=np.uint8)
        if corr.shape != masks.shape or corr.ndim != 2:
            raise ValueError(
                f"Expected matching 2D matrices; got traffic={corr.shape}, masks={masks.shape}."
            )

        n, L = masks.shape
        preds = np.empty(n, dtype=np.float64)
        for idx in range(n):
            avail_indices = np.flatnonzero(masks[idx] == 1)
            if len(avail_indices) > 0:
                last_idx = int(avail_indices[-1])
                val = float(corr[idx, last_idx])
                if not np.isfinite(val):
                    raise ValueError(
                        f"Available observation at sample {idx}, step {last_idx} is non-finite."
                    )
                preds[idx] = val
            elif fallback_lookup is not None and target_timestamps is not None:
                ts = pd.Timestamp(target_timestamps[idx])
                preds[idx] = fallback_lookup.lookup(int(ts.day_of_week), int(ts.hour))
            else:
                raise ValueError(
                    f"Sample {idx} has zero available observations and no fallback provided."
                )
        return preds


class SeasonalAverageBaseline:
    """Predict next-hour traffic from frozen training-only weekday/hour historical profiles."""

    def __init__(self, fallback_lookup: HistoricalFallbackLookup) -> None:
        self.fallback_lookup = fallback_lookup

    @classmethod
    def from_json(cls, path: str | Path) -> SeasonalAverageBaseline:
        """Load seasonal baseline directly from frozen historical_profiles.json."""
        return cls(HistoricalFallbackLookup.from_json(path))

    def predict(self, target_timestamps: np.ndarray | pd.DatetimeIndex) -> np.ndarray:
        """Predict (N,) vehicles/hour for known target timestamps (invariant to recent outages)."""
        ts_idx = pd.DatetimeIndex(target_timestamps)
        if len(ts_idx) == 0:
            raise ValueError("Cannot predict on empty target_timestamps.")
        preds = np.array(
            [self.fallback_lookup.lookup(int(ts.day_of_week), int(ts.hour)) for ts in ts_idx],
            dtype=np.float64,
        )
        return preds


def flatten_windows_for_xgboost(X: np.ndarray) -> np.ndarray:
    """Flatten (N, L, F) model-ready sequence arrays into (N, L * F) tabular features."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tensor (N, L, F); got {arr.shape}.")
    return arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2])


class XGBoostTrafficBaseline:
    """Wrapper for Standard (V1, 168 features) and Robust (V4, 216 features) XGBoost models."""

    def __init__(
        self,
        variant: str,
        seed: int,
        xgb_params: dict[str, Any] | None = None,
    ) -> None:
        key = variant.strip().upper()
        if key not in {"V1", "V4"}:
            raise ValueError(f"XGBoost baseline supports 'V1' or 'V4'; got {variant!r}.")
        self.variant = key
        self.baseline_name = "xgboost_standard" if key == "V1" else "xgboost_robust"
        self.seed = int(seed)

        cfg = load_config()
        default_params = dict(cfg.get("baselines", {}).get("xgboost", {}))
        if xgb_params:
            default_params.update(xgb_params)

        self.hyperparameters: dict[str, Any] = {
            "objective": str(default_params.get("objective", "reg:squarederror")),
            "n_estimators": int(default_params.get("n_estimators", 300)),
            "max_depth": int(default_params.get("max_depth", 6)),
            "learning_rate": float(default_params.get("learning_rate", 0.05)),
            "subsample": float(default_params.get("subsample", 1.0)),
            "colsample_bytree": float(default_params.get("colsample_bytree", 1.0)),
            "tree_method": str(default_params.get("tree_method", "hist")),
            "device": str(default_params.get("device", "cpu")),
            "n_jobs": int(default_params.get("n_jobs", 6)),
            "random_state": self.seed,
        }
        self.model = xgb.XGBRegressor(**self.hyperparameters)
        self.expected_flat_dim = 24 * (7 if key == "V1" else 9)
        self.is_fitted = False

    def fit_from_robust_dataset(self, train_dataset: TrafficGuardRobustDataset) -> dict[str, Any]:
        """Fit XGBoost on normalized training targets without ever accessing test data."""
        if train_dataset.split != "train":
            raise ValueError(f"XGBoost training forbids non-train split {train_dataset.split!r}.")
        if train_dataset.version != self.variant:
            raise ValueError(
                f"Dataset version {train_dataset.version} != baseline variant {self.variant}."
            )
        X_flat = flatten_windows_for_xgboost(train_dataset._X_tensor.numpy())
        if X_flat.shape[1] != self.expected_flat_dim:
            raise ValueError(
                f"Expected flattened width {self.expected_flat_dim}; got {X_flat.shape[1]}."
            )
        y_norm = train_dataset.y.numpy().reshape(-1)
        self.model.fit(X_flat, y_norm)
        self.is_fitted = True
        return {
            "sample_count": int(X_flat.shape[0]),
            "flattened_features": int(X_flat.shape[1]),
        }

    def predict_raw(self, X_3d: np.ndarray, scaler: TrafficVolumeScaler) -> np.ndarray:
        """Predict standardized outputs from (N, 24, F) and inverse-transform to vehicles/hour."""
        if not self.is_fitted:
            raise RuntimeError("XGBoostTrafficBaseline must be fitted or loaded before predict().")
        X_flat = flatten_windows_for_xgboost(X_3d)
        if X_flat.shape[1] != self.expected_flat_dim:
            raise ValueError(
                f"Expected flattened width {self.expected_flat_dim}; got {X_flat.shape[1]}."
            )
        pred_norm = self.model.predict(X_flat).astype(np.float64)
        return np.asarray(scaler.inverse_transform(pred_norm), dtype=np.float64)

    def save(self, output_dir: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        """Persist native XGBoost JSON model + JSON metadata (no pickle)."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "xgb_model.json"
        meta_path = out_dir / "xgb_metadata.json"

        self.model.save_model(model_path)
        metadata = {
            "baseline_name": self.baseline_name,
            "variant": self.variant,
            "seed": self.seed,
            "expected_flat_dim": self.expected_flat_dim,
            "hyperparameters": self.hyperparameters,
            "model_filename": model_path.name,
            **(extra_metadata or {}),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, model_dir: str | Path) -> XGBoostTrafficBaseline:
        """Reload native XGBoost JSON model and validate metadata."""
        d = Path(model_dir)
        meta = json.loads((d / "xgb_metadata.json").read_text(encoding="utf-8"))
        wrapper = cls(
            variant=meta["variant"],
            seed=meta["seed"],
            xgb_params=meta["hyperparameters"],
        )
        wrapper.model.load_model(d / meta["model_filename"])
        wrapper.is_fitted = True
        return wrapper


def run_baseline_suite(
    baseline: str = "all",
    seed: int = 42,
    mode: str = "pilot",
    n_estimators: int | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Evaluate Persistence & Seasonal baselines and fit Standard/Robust XGBoost on train/val."""
    from trafficguard.evaluation.metrics import compute_regression_metrics
    from trafficguard.training.validation import SharedValidationProtocol
    from trafficguard.utils.config import resolve_project_path

    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    ckpt_root = resolve_project_path(cfg["paths"]["checkpoints"]) / mode / "baselines"

    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
    fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
    val_proto = SharedValidationProtocol.from_config(config_path=config_path)
    y_val_raw = val_proto.y_raw.reshape(-1)

    results: dict[str, Any] = {"mode": mode, "seed": seed, "baselines": {}}

    if baseline in {"all", "persistence"}:
        pers = PersistenceBaseline()
        corr_val = val_proto.val_base.traffic_raw.copy()
        corr_val[val_proto.mixed_masks == 0] = float("nan")
        pred_mixed = pers.predict(
            corrupted_traffic_matrix=corr_val,
            observation_masks=val_proto.mixed_masks,
            target_timestamps=val_proto.target_timestamps,
            fallback_lookup=fallback,
        )
        pred_clean = pers.predict(
            corrupted_traffic_matrix=val_proto.val_base.traffic_raw,
            observation_masks=val_proto.clean_masks,
        )
        results["baselines"]["persistence"] = {
            "val_mixed": compute_regression_metrics(y_val_raw, pred_mixed),
            "val_clean": compute_regression_metrics(y_val_raw, pred_clean),
        }

    if baseline in {"all", "seasonal"}:
        seas = SeasonalAverageBaseline(fallback)
        pred_seas = seas.predict(val_proto.target_timestamps)
        results["baselines"]["seasonal_average"] = {
            "val_mixed": compute_regression_metrics(y_val_raw, pred_seas),
            "val_clean": compute_regression_metrics(y_val_raw, pred_seas),
        }

    xgb_overrides = {"n_estimators": int(n_estimators)} if n_estimators is not None else None
    if baseline in {"all", "xgboost_standard"}:
        train_v1 = TrafficGuardRobustDataset.from_config(
            split="train", version="V1", mode="train", config_path=config_path, experiment_seed=seed
        )
        xgb_std = XGBoostTrafficBaseline(variant="V1", seed=seed, xgb_params=xgb_overrides)
        fit_info = xgb_std.fit_from_robust_dataset(train_v1)
        x_val_mixed_v1 = val_proto.mixed_v4_tensor[:, :, :7].numpy()
        x_val_clean_v1 = val_proto.clean_v4_tensor[:, :, :7].numpy()
        save_dir = ckpt_root / "xgboost_standard" / f"seed_{seed}"
        xgb_std.save(
            save_dir,
            extra_metadata={"preprocessing_fingerprint": val_proto.preprocessing_fingerprint},
        )
        reloaded = XGBoostTrafficBaseline.load(save_dir)
        pred_m = reloaded.predict_raw(x_val_mixed_v1, scaler)
        pred_c = reloaded.predict_raw(x_val_clean_v1, scaler)
        results["baselines"]["xgboost_standard"] = {
            **fit_info,
            "n_estimators": xgb_std.hyperparameters["n_estimators"],
            "model_dir": str(save_dir),
            "val_mixed": compute_regression_metrics(y_val_raw, pred_m),
            "val_clean": compute_regression_metrics(y_val_raw, pred_c),
        }

    if baseline in {"all", "xgboost_robust"}:
        train_v4 = TrafficGuardRobustDataset.from_config(
            split="train",
            version="V4",
            mode="train",
            config_path=config_path,
            experiment_seed=seed,
            epoch=0,
        )
        xgb_rob = XGBoostTrafficBaseline(variant="V4", seed=seed, xgb_params=xgb_overrides)
        fit_info = xgb_rob.fit_from_robust_dataset(train_v4)
        x_val_mixed_v4 = val_proto.mixed_v4_tensor.numpy()
        x_val_clean_v4 = val_proto.clean_v4_tensor.numpy()
        save_dir = ckpt_root / "xgboost_robust" / f"seed_{seed}"
        xgb_rob.save(
            save_dir,
            extra_metadata={"preprocessing_fingerprint": val_proto.preprocessing_fingerprint},
        )
        reloaded = XGBoostTrafficBaseline.load(save_dir)
        pred_m = reloaded.predict_raw(x_val_mixed_v4, scaler)
        pred_c = reloaded.predict_raw(x_val_clean_v4, scaler)
        results["baselines"]["xgboost_robust"] = {
            **fit_info,
            "n_estimators": xgb_rob.hyperparameters["n_estimators"],
            "model_dir": str(save_dir),
            "val_mixed": compute_regression_metrics(y_val_raw, pred_m),
            "val_clean": compute_regression_metrics(y_val_raw, pred_c),
        }

    return results
