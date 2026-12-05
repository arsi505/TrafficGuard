"""Integration tests executed against the genuine acquired UCI dataset (offline)."""

from __future__ import annotations

import json

import pytest

from trafficguard.data.audit import run_dataset_audit
from trafficguard.data.download import acquire_dataset, compute_sha256
from trafficguard.data.schema import load_raw_csv, validate_schema
from trafficguard.utils.config import load_config, resolve_project_path

pytestmark = pytest.mark.integration


def test_real_dataset_integrity_and_idempotent_verification() -> None:
    """Verify the genuine downloaded dataset exists, matches manifest SHA-256, and is untouched."""
    cfg = load_config()
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    ds_path = raw_dir / cfg["dataset"]["expected_filename"]
    manifest_path = raw_dir / "dataset_manifest.json"

    assert ds_path.is_file(), "Real dataset file missing; run scripts/download_dataset.py first."
    assert manifest_path.is_file(), "Dataset manifest missing."

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded_sha = manifest["files"]["dataset"]["sha256"]
    actual_sha = compute_sha256(ds_path)
    assert actual_sha == recorded_sha

    # Offline idempotent re-run must not modify or re-download the dataset
    res = acquire_dataset(force=False)
    assert res.status == "verified_existing"
    assert res.dataset_sha256 == recorded_sha
    assert compute_sha256(ds_path) == recorded_sha


def test_real_dataset_schema_audit_and_preservation() -> None:
    """Verify schema, independent audit consistency, and raw file checksum preservation."""
    cfg = load_config()
    raw_dir = resolve_project_path(cfg["paths"]["data_raw"])
    ds_path = raw_dir / cfg["dataset"]["expected_filename"]
    before_sha = compute_sha256(ds_path)

    df = load_raw_csv(ds_path)
    schema = validate_schema(df, raise_on_structural_error=True)
    assert schema.is_structurally_valid is True
    assert schema.column_count == 9
    assert schema.null_counts["holiday"] == 0
    assert schema.categorical_summaries["holiday"]["none_literal_count"] > 0

    report = run_dataset_audit(write_outputs=False)
    assert report["dataset_metadata"]["source_sha256"] == before_sha
    assert report["dimensions"]["raw_row_count"] == len(df)
    assert report["forecasting_window_feasibility"][1]["window_length_hours"] == 24
    assert report["forecasting_window_feasibility"][1]["valid_samples"] > 0

    after_sha = compute_sha256(ds_path)
    assert after_sha == before_sha
