"""Isolated CSV and JSON export builders with complete provenance metadata."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd


def export_dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any filtered dataframe cleanly to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def build_forecast_export_payload(
    window_bundle: dict[str, Any],
    sim_bundle: dict[str, Any],
    inference_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build structured JSON export containing forecast predictions, masks, and metadata."""
    ts_strs = [str(t) for t in sim_bundle["historical_timestamps"]]
    return {
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "export_source": "TrafficGuard Interactive Research Application (Isolated from D7 files)",
        "sample_metadata": {
            "partition": window_bundle["partition"],
            "window_idx": window_bundle["window_idx"],
            "sample_id": window_bundle["sample_id"],
            "window_start_timestamp": str(window_bundle["window_start_timestamp"]),
            "target_timestamp": str(window_bundle["target_timestamp"]),
            "actual_target_raw_vph": float(window_bundle["target_raw"]),
        },
        "simulation_metadata": {
            "simulation_mode": sim_bundle["simulation_mode"],
            "scenario_id": sim_bundle["scenario_id"],
            "pattern": sim_bundle["pattern"],
            "missing_count": int(sim_bundle["missing_count"]),
            "is_held_out": bool(sim_bundle["is_held_out"]),
            "seed_used": int(sim_bundle["seed_used"]),
            "mask_sha256": sim_bundle["mask_sha256"],
        },
        "models_and_predictions": [
            {
                "architecture": r.get("architecture"),
                "version": r.get("version"),
                "seed": r.get("seed"),
                "checkpoint_identity": r.get("run_id"),
                "device_used": r.get("device_used"),
                "predicted_raw_vph": r.get("predicted_raw"),
                "abs_error_vph": r.get("abs_error"),
                "signed_error_vph": r.get("signed_error"),
                "latency_ms": r.get("latency_ms"),
            }
            for r in inference_rows
        ],
        "window_trace": [
            {
                "step": i,
                "timestamp": ts_strs[i],
                "observation_mask": int(sim_bundle["observation_mask"][i]),
                "raw_staleness": int(sim_bundle["raw_staleness"][i]),
                "normalized_staleness": float(sim_bundle["normalized_staleness"][i]),
                "imputed_traffic_raw": float(sim_bundle["imputed_traffic_raw"][i]),
                "corrupted_traffic_raw": (
                    None
                    if pd.isna(sim_bundle["corrupted_traffic_raw"][i])
                    else float(sim_bundle["corrupted_traffic_raw"][i])
                ),
            }
            for i in range(len(ts_strs))
        ],
    }


def export_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize metadata/simulation export dict to formatted JSON bytes."""
    return json.dumps(payload, indent=2).encode("utf-8")


def build_simulation_diagnostics_df(
    sim_bundle: dict[str, Any], reveal_hidden: bool
) -> pd.DataFrame:
    """Create tabular 24-hour imputation, mask, and staleness diagnostic table."""
    df = pd.DataFrame(
        {
            "step_idx": list(range(len(sim_bundle["historical_timestamps"]))),
            "timestamp": [str(t) for t in sim_bundle["historical_timestamps"]],
            "observation_mask": sim_bundle["observation_mask"].astype(int),
            "status": ["Observed" if m == 1 else "Missing" for m in sim_bundle["observation_mask"]],
            "corrupted_input_raw_vph": sim_bundle["corrupted_traffic_raw"],
            "causally_imputed_raw_vph": sim_bundle["imputed_traffic_raw"],
            "raw_staleness_hours": sim_bundle["raw_staleness"].astype(int),
            "normalized_staleness": sim_bundle["normalized_staleness"],
        }
    )
    if reveal_hidden:
        df["retrospective_hidden_original_vph"] = sim_bundle["clean_traffic_raw"]
    return df
