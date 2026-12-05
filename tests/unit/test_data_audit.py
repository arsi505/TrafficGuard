"""Unit tests for dataset acquisition, schema validation, and audit logic.

All datasets constructed in this file are small SYNTHETIC TEST FIXTURES with
independently verifiable expected outcomes; they do not represent real traffic
observations.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from trafficguard.data.audit import (
    analyze_temporal_continuity,
    assess_chronological_splits,
    consolidate_unique_timestamps,
    count_feasible_windows,
)
from trafficguard.data.download import (
    DatasetAcquisitionError,
    acquire_dataset,
    compute_sha256,
    safe_extract_zip,
)
from trafficguard.data.schema import (
    EXPECTED_COLUMNS,
    SchemaValidationError,
    load_raw_csv,
    validate_schema,
)


def _make_synthetic_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a synthetic test DataFrame matching the 9-column schema."""
    base = {
        "holiday": "None",
        "temp": 285.0,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20,
        "weather_main": "Clouds",
        "weather_description": "few clouds",
        "date_time": "2020-01-01 00:00:00",
        "traffic_volume": 1000,
    }
    records = [{**base, **r} for r in rows]
    return pd.DataFrame(records, columns=list(EXPECTED_COLUMNS))


def test_valid_schema_and_holiday_none_preservation(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify valid schema and preservation of literal 'None' holiday."""
    df_in = _make_synthetic_df(
        [
            {"holiday": "None", "date_time": "2020-01-01 00:00:00", "traffic_volume": 500},
            {"holiday": "New Years Day", "date_time": "2020-01-01 01:00:00", "traffic_volume": 400},
        ]
    )
    csv_gz = tmp_path / "synthetic.csv.gz"
    df_in.to_csv(csv_gz, index=False, compression="gzip")

    loaded = load_raw_csv(csv_gz)
    assert loaded["holiday"].tolist() == ["None", "New Years Day"]
    assert int(loaded["holiday"].isna().sum()) == 0

    report = validate_schema(loaded, raise_on_structural_error=True)
    assert report.is_structurally_valid is True
    assert report.has_data_quality_issues is False
    assert report.missing_columns == []
    assert report.categorical_summaries["holiday"]["none_literal_count"] == 1


def test_missing_required_columns_raises() -> None:
    """SYNTHETIC FIXTURE: Verify missing required columns fail structural validation."""
    df = _make_synthetic_df([{}]).drop(columns=["traffic_volume", "date_time"])
    report = validate_schema(df, raise_on_structural_error=False)
    assert report.is_structurally_valid is False
    assert set(report.missing_columns) == {"date_time", "traffic_volume"}

    with pytest.raises(SchemaValidationError):
        validate_schema(df, raise_on_structural_error=True)


def test_invalid_timestamp_detection() -> None:
    """SYNTHETIC FIXTURE: Verify unparseable timestamps are flagged without silent repair."""
    df = _make_synthetic_df(
        [
            {"date_time": "2020-01-01 00:00:00", "traffic_volume": 100},
            {"date_time": "not-a-timestamp", "traffic_volume": 200},
        ]
    )
    report = validate_schema(df)
    assert report.is_structurally_valid is True
    assert report.invalid_timestamp_count == 1
    assert report.has_data_quality_issues is True


def test_duplicates_repeated_and_conflicting_targets() -> None:
    """SYNTHETIC FIXTURE: Distinguish exact dups, agreeing weather dups, and target conflicts."""
    df = _make_synthetic_df(
        [
            # Exact duplicate pair at 00:00 (traffic=100)
            {"date_time": "2020-01-01 00:00:00", "traffic_volume": 100, "weather_main": "Clear"},
            {"date_time": "2020-01-01 00:00:00", "traffic_volume": 100, "weather_main": "Clear"},
            # Repeated timestamp at 01:00 with differing weather but agreeing traffic=200
            {"date_time": "2020-01-01 01:00:00", "traffic_volume": 200, "weather_main": "Rain"},
            {"date_time": "2020-01-01 01:00:00", "traffic_volume": 200, "weather_main": "Mist"},
            # Conflicting traffic volumes at 02:00 (300 vs 999) -> must be excluded
            {"date_time": "2020-01-01 02:00:00", "traffic_volume": 300, "weather_main": "Clouds"},
            {"date_time": "2020-01-01 02:00:00", "traffic_volume": 999, "weather_main": "Clouds"},
            # Single clean row at 03:00
            {"date_time": "2020-01-01 03:00:00", "traffic_volume": 400},
        ]
    )

    consolidated, dup_report = consolidate_unique_timestamps(df)
    assert dup_report["exact_duplicate_excess_rows"] == 1
    assert dup_report["exact_duplicate_involved_rows"] == 2
    assert dup_report["unique_valid_timestamps"] == 4
    assert dup_report["repeated_timestamp_groups"] == 3
    assert dup_report["repeated_timestamp_rows"] == 6
    assert dup_report["agreeing_traffic_groups"] == 2
    assert dup_report["conflicting_traffic_groups"] == 1
    assert dup_report["agreeing_with_weather_differences_groups"] == 1
    # Consolidated keeps 00:00, 01:00, 03:00 (excludes conflicting 02:00)
    assert len(consolidated) == 3
    assert consolidated["_traffic_num"].tolist() == [100, 200, 400]


def test_missing_hours_and_continuous_segments() -> None:
    """SYNTHETIC FIXTURE: Verify hourly grid gaps and contiguous segment lengths."""
    # Segment 1: 00, 01, 02 (len 3) -> 2h missing (03, 04) -> Segment 2: 05, 06 (len 2)
    timestamps = pd.Series(
        pd.to_datetime(
            [
                "2020-01-01 00:00:00",
                "2020-01-01 01:00:00",
                "2020-01-01 02:00:00",
                "2020-01-01 05:00:00",
                "2020-01-01 06:00:00",
            ]
        )
    )
    continuity, seg_df, gap_df = analyze_temporal_continuity(timestamps)
    assert continuity["expected_nominal_hourly_timestamps"] == 7
    assert continuity["absent_hourly_timestamps"] == 2
    assert continuity["missing_hour_pct"] == pytest.approx(2 / 7 * 100.0)
    assert continuity["intervals_exceeding_1h"] == 1
    assert seg_df["length_hours"].tolist() == [3, 2]
    assert gap_df["missing_hours"].tolist() == [2.0]


def test_forecasting_window_counts_and_chronological_splits() -> None:
    """SYNTHETIC FIXTURE: Verify exact window feasibility and conservative split boundaries."""
    # Segment A: 15 consecutive hours (00:00 .. 14:00)
    # Gap: 15:00 missing (1h)
    # Segment B: 5 consecutive hours (16:00 .. 20:00)
    # Total eligible timestamps = 20
    ts_list = list(pd.date_range("2020-01-01 00:00:00", periods=15, freq="1h")) + list(
        pd.date_range("2020-01-01 16:00:00", periods=5, freq="1h")
    )
    ts_series = pd.Series(ts_list)

    # For L=12, H=1: Seg A has 15-12 = 3 valid windows; Seg B has 0 (len 5 < 13) -> total = 3
    res_12 = count_feasible_windows(ts_series, window_length=12, horizon=1)
    assert res_12["eligible_target_timestamps"] == 20
    assert res_12["valid_samples"] == 3
    assert res_12["rejected_total"] == 17

    # Split 60/20/20 on 20 timestamps -> train=12, val=4, test=4
    splits = assess_chronological_splits(
        ts_series,
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        window_lengths=(2, 12),
        horizon=1,
    )
    assert splits["partitions"]["train"]["timestamp_count"] == 12
    assert splits["partitions"]["val"]["timestamp_count"] == 4
    assert splits["partitions"]["test"]["timestamp_count"] == 4
    # Within train (12 consecutive hours): L=2 gives 12 - 2 = 10 conservative windows
    assert splits["partitions"]["train"]["conservative_within_partition_windows"]["L2"] == 10
    # Val has 09:00? Wait: indices 12..15 are 12:00, 13:00, 14:00, 16:00 -> only 3 consecutive (12,13,14) -> 1 window for L=2
    assert splits["partitions"]["val"]["conservative_within_partition_windows"]["L2"] == 1


def test_checksum_and_safe_zip_extraction(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify SHA-256 calculation and path-traversal ZIP protection."""
    sample_file = tmp_path / "payload.bin"
    payload = b"trafficguard-checksum-check"
    sample_file.write_bytes(payload)
    assert compute_sha256(sample_file) == hashlib.sha256(payload).hexdigest()

    malicious_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("../../evil.txt", "blocked")

    with pytest.raises(DatasetAcquisitionError):
        safe_extract_zip(malicious_zip, tmp_path / "out")


def test_idempotent_acquisition_without_network(tmp_path: Path) -> None:
    """SYNTHETIC FIXTURE: Verify repeated acquisition preserves valid local source files."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    gz_path = raw_dir / "Metro_Interstate_Traffic_Volume.csv.gz"
    zip_path = raw_dir / "metro+interstate+traffic+volume.zip"

    csv_bytes = b"holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,weather_description,date_time,traffic_volume\nNone,288.0,0.0,0.0,0,Clear,sky is clear,2020-01-01 00:00:00,100\n"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(csv_bytes)
    gz_bytes = buf.getvalue()
    gz_path.write_bytes(gz_bytes)

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Metro_Interstate_Traffic_Volume.csv.gz", gz_bytes)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "paths": {"data_raw": str(raw_dir)},
                "dataset": {
                    "name": "Metro Interstate Traffic Volume",
                    "dataset_id": 492,
                    "archive_url": "https://example.invalid/unused.zip",
                    "archive_filename": "metro+interstate+traffic+volume.zip",
                    "expected_filename": "Metro_Interstate_Traffic_Volume.csv.gz",
                },
            }
        ),
        encoding="utf-8",
    )

    first = acquire_dataset(config_path=cfg_path, raw_dir=raw_dir, force=False)
    second = acquire_dataset(config_path=cfg_path, raw_dir=raw_dir, force=False)
    assert first.status == "verified_existing"
    assert second.status == "verified_existing"
    assert first.dataset_sha256 == second.dataset_sha256
    assert (raw_dir / "dataset_manifest.json").is_file()
