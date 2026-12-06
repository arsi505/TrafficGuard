"""Focused Phase D9 regression tests for export sanitization, edge cases, portability, and launcher."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trafficguard.utils.config import get_project_root, load_config, resolve_project_path

ROOT = get_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.services.dataset_service import get_window_sample_bundle  # noqa: E402
from dashboard.services.export_service import (  # noqa: E402
    build_forecast_export_payload,
    export_dataframe_csv_bytes,
    export_json_bytes,
)
from dashboard.services.inference_service import run_live_single_inference  # noqa: E402
from dashboard.services.model_service import load_production_model_cached  # noqa: E402
from dashboard.services.robustness_service import simulate_window_for_dashboard  # noqa: E402


def test_production_model_metadata_uses_portable_relative_path() -> None:
    """Checkpoint metadata returned by model_service must never expose machine-specific absolute paths."""
    bundle = load_production_model_cached("cnn", "V3", 2026, device_str="cpu")
    ckpt_str = str(bundle["checkpoint_path"])
    assert not Path(ckpt_str).is_absolute()
    assert ckpt_str == "checkpoints/production/cnn/V3/seed_2026/best_model.pt"


def test_forecast_export_contains_no_absolute_workspace_paths() -> None:
    """CSV and JSON forecast exports must not leak machine-specific root paths."""
    wb = get_window_sample_bundle("test", 0)
    sim = simulate_window_for_dashboard(
        wb, pattern="recent", missing_count=6, simulation_mode="interactive", custom_seed=12345
    )
    pred = run_live_single_inference(
        sim["inputs_by_version"]["V3"], sim["target_raw"], "cnn", "V3", 2026, "cpu"
    )
    export_df = pd.DataFrame([pred]).drop(columns=["checkpoint_path"], errors="ignore")
    export_df["checkpoint_identity"] = export_df["run_id"]
    csv_text = export_dataframe_csv_bytes(export_df).decode("utf-8")
    json_text = export_json_bytes(build_forecast_export_payload(wb, sim, [pred])).decode("utf-8")

    assert ":\\" not in csv_text
    assert ":\\" not in json_text
    assert json.loads(json_text)["simulation_metadata"]["seed_used"] == 12345


def test_invalid_user_inputs_raise_explicit_errors() -> None:
    """Invalid architecture, version, seed, pattern, missing_count, or window index must raise."""
    wb = get_window_sample_bundle("test", 0)
    with pytest.raises(IndexError):
        get_window_sample_bundle("test", 999999)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        run_live_single_inference(
            wb["clean_model_input_v1"], wb["target_raw"], "invalid_arch", "V3", 42
        )
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        run_live_single_inference(wb["clean_model_input_v1"], wb["target_raw"], "cnn", "V9", 42)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        run_live_single_inference(wb["clean_model_input_v1"], wb["target_raw"], "cnn", "V3", 999)
    with pytest.raises((ValueError, KeyError)):
        simulate_window_for_dashboard(wb, pattern="recent", missing_count=5)
    with pytest.raises((ValueError, KeyError)):
        simulate_window_for_dashboard(wb, pattern="nonexistent_pattern", missing_count=6)


def test_independent_metric_recalculation_matches_csv_sample() -> None:
    """Independent raw arithmetic recalculation must match test_metrics_per_run.csv."""
    cfg = load_config()
    pred_dir = resolve_project_path(cfg["paths"]["predictions"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])
    per_run = pd.read_csv(metrics_dir / "test_metrics_per_run.csv")
    row = per_run[
        (per_run["architecture"] == "cnn")
        & (per_run["version"] == "V3")
        & (per_run["seed"] == 2026)
        & (per_run["scenario_id"] == "recent_k12")
    ].iloc[0]

    with np.load(pred_dir / "test_shared_context.npz", allow_pickle=False) as ctx:
        y_true = ctx["y_true_raw"].astype(np.float64)
    with np.load(pred_dir / "runs" / f"{row['run_id']}.npz", allow_pickle=False) as zf:
        sc_list = [bytes(s).decode("ascii") for s in zf["scenario_ids"]]
        yp = zf["y_pred_raw"][sc_list.index("recent_k12")].astype(np.float64)

    err = yp - y_true
    mae = float(np.sum(np.abs(err)) / len(y_true))
    rmse = float(math.sqrt(float(np.sum(err * err) / len(y_true))))
    assert abs(mae - float(row["mae"])) < 1e-2
    assert abs(rmse - float(row["rmse"])) < 1e-2


def test_external_working_directory_portability_and_launcher_missing_venv(tmp_path: Path) -> None:
    """Config loading works from external CWD and launcher fails gracefully when .venv is absent."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; sys.path.insert(0, r'{ROOT}'); "
            "from trafficguard.utils.config import load_config; "
            "print(load_config()['project']['name'])",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "TrafficGuard" in proc.stdout

    space_dir = tmp_path / "dir with spaces"
    space_dir.mkdir()
    bat_copy = space_dir / "run_trafficguard.bat"
    shutil.copy(ROOT / "run_trafficguard.bat", bat_copy)
    bat_proc = subprocess.run(
        ["cmd", "/c", str(bat_copy)], capture_output=True, text=True, check=False
    )
    assert bat_proc.returncode == 1
    assert "TrafficGuard virtual environment missing" in bat_proc.stdout
