"""Compact, pickle-free prediction artifact serialization and manifest management."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from trafficguard.data.download import compute_sha256
from trafficguard.training.experiment import to_project_relative
from trafficguard.utils.config import load_config, resolve_project_path


def _timestamps_to_unix_seconds(timestamps: np.ndarray) -> np.ndarray:
    """Convert numpy datetime64 or ISO string timestamps to int64 UTC epoch seconds."""
    dt = np.asarray(timestamps, dtype="datetime64[s]")
    return dt.astype(np.int64)


def save_test_shared_context(
    predictions_dir: Path,
    sample_ids: np.ndarray,
    target_timestamps: np.ndarray,
    y_true_raw: np.ndarray,
    y_true_norm: np.ndarray,
) -> Path:
    """Save shared test-split target ground truth and timestamps without pickle."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / "test_shared_context.npz"
    np.savez_compressed(
        out_path,
        sample_ids=np.asarray(sample_ids, dtype=np.int64).reshape(-1),
        target_timestamps_unix_s=_timestamps_to_unix_seconds(target_timestamps).reshape(-1),
        y_true_raw=np.asarray(y_true_raw, dtype=np.float32).reshape(-1),
        y_true_norm=np.asarray(y_true_norm, dtype=np.float32).reshape(-1),
    )
    return out_path


def save_run_predictions(
    predictions_dir: Path,
    run_id: str,
    scenario_ids: list[str],
    y_pred_raw_matrix: np.ndarray,
) -> Path:
    """Save one run's (21, N) predictions as compressed pickle-free float32 .npz."""
    runs_dir = predictions_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(y_pred_raw_matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(scenario_ids):
        raise ValueError(f"Expected (num_scenarios={len(scenario_ids)}, N); got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite predictions detected for run {run_id}.")

    # Fixed-width ASCII S32 avoids Python object arrays (zero pickle required).
    sc_bytes = np.asarray([s.encode("ascii") for s in scenario_ids], dtype="S32")
    out_path = runs_dir / f"{run_id}.npz"
    np.savez_compressed(out_path, scenario_ids=sc_bytes, y_pred_raw=arr)
    return out_path


def load_test_shared_context(
    predictions_dir: str | Path | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, np.ndarray]:
    """Load shared test context strictly with allow_pickle=False."""
    p_dir = (
        resolve_project_path(predictions_dir)
        if predictions_dir is not None
        else resolve_project_path(load_config(config_path)["paths"]["predictions"])
    )
    with np.load(p_dir / "test_shared_context.npz", allow_pickle=False) as zf:
        ts_sec = zf["target_timestamps_unix_s"].astype("datetime64[s]")
        return {
            "sample_ids": zf["sample_ids"],
            "target_timestamps": ts_sec,
            "y_true_raw": zf["y_true_raw"].astype(np.float64),
            "y_true_norm": zf["y_true_norm"].astype(np.float64),
        }


def load_run_predictions(
    run_id: str,
    scenario_id: str | None = None,
    predictions_dir: str | Path | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Load one run's saved predictions cleanly without pickle."""
    p_dir = (
        resolve_project_path(predictions_dir)
        if predictions_dir is not None
        else resolve_project_path(load_config(config_path)["paths"]["predictions"])
    )
    path = p_dir / "runs" / f"{run_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Saved predictions not found for run {run_id}: {path}")
    with np.load(path, allow_pickle=False) as zf:
        sc_list = [bytes(x).decode("ascii") for x in zf["scenario_ids"]]
        mat = zf["y_pred_raw"]
        if scenario_id is not None:
            if scenario_id not in sc_list:
                raise KeyError(f"Scenario {scenario_id!r} missing in {path}.")
            idx = sc_list.index(scenario_id)
            return {
                "run_id": run_id,
                "scenario_id": scenario_id,
                "y_pred_raw": mat[idx].astype(np.float64),
            }
        return {"run_id": run_id, "scenario_ids": sc_list, "y_pred_raw": mat.astype(np.float64)}


def write_prediction_manifest(
    predictions_dir: Path,
    metrics_dir: Path,
    shared_context_path: Path,
    run_entries: list[dict[str, Any]],
    scenario_ids: list[str],
    test_sample_count: int,
) -> Path:
    """Write prediction_manifest.json indexing all saved prediction archives."""
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "pickle_free": True,
        "dtype": "float32",
        "test_sample_count": int(test_sample_count),
        "scenario_count": int(len(scenario_ids)),
        "scenario_ids": list(scenario_ids),
        "run_file_count": int(len(run_entries)),
        "total_run_scenario_combinations": int(len(run_entries) * len(scenario_ids)),
        "logical_predictions_total": int(len(run_entries) * len(scenario_ids) * test_sample_count),
        "shared_context": {
            "path": to_project_relative(shared_context_path),
            "sha256": compute_sha256(shared_context_path),
            "size_bytes": int(shared_context_path.stat().st_size),
        },
        "runs": run_entries,
    }
    out_path = metrics_dir / "prediction_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
