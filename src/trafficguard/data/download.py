"""Idempotent, integrity-verified dataset acquisition for TrafficGuard."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from trafficguard.utils.config import load_config, resolve_project_path

logger = logging.getLogger(__name__)


class DatasetAcquisitionError(RuntimeError):
    """Raised when official dataset download, validation, or extraction fails."""


@dataclass(frozen=True)
class AcquisitionResult:
    """Summary of dataset acquisition and integrity verification."""

    status: str
    archive_path: Path
    dataset_path: Path
    manifest_path: Path
    dataset_sha256: str
    archive_sha256: str


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the hexadecimal SHA-256 digest of a file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_gzip_file(file_path: Path) -> bool:
    """Check gzip magic header and verify stream integrity by reading headers/content."""
    if not file_path.is_file() or file_path.stat().st_size < 18:
        return False
    try:
        with file_path.open("rb") as raw_fh:
            if raw_fh.read(2) != b"\x1f\x8b":
                return False
        with gzip.open(file_path, "rb") as gz_fh:
            first_line = gz_fh.readline()
            return len(first_line) > 0
    except OSError:
        return False


def is_valid_zip_archive(file_path: Path) -> bool:
    """Verify that a file is a genuine ZIP archive (not an HTML error page)."""
    if not file_path.is_file() or file_path.stat().st_size < 4:
        return False
    with file_path.open("rb") as fh:
        prefix = fh.read(512).lstrip()
    lowered = prefix.lower()
    if lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html"):
        return False
    if not prefix.startswith(b"PK\x03\x04"):
        return False
    return zipfile.is_zipfile(file_path)


def safe_extract_zip(archive_path: Path, destination_dir: Path) -> list[Path]:
    """Safely extract ZIP contents while blocking path traversal and symlink escapes."""
    if not is_valid_zip_archive(archive_path):
        raise DatasetAcquisitionError(f"Invalid or corrupted ZIP archive: {archive_path}")

    dest_resolved = destination_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted_paths: list[Path] = []

    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts or member_path.drive:
                raise DatasetAcquisitionError(
                    f"Blocked unsafe archive member path: {info.filename}"
                )
            # Reject POSIX symlinks stored in external attributes if any
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise DatasetAcquisitionError(f"Blocked symlink member in archive: {info.filename}")

            target_path = (dest_resolved / member_path).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise DatasetAcquisitionError(
                    f"Archive member escapes destination directory: {info.filename}"
                )

            if info.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, tempfile.NamedTemporaryFile(
                dir=target_path.parent, prefix=".extract_", delete=False
            ) as tmp_out:
                shutil.copyfileobj(src, tmp_out)
                tmp_name = Path(tmp_out.name)
            os.replace(tmp_name, target_path)
            extracted_paths.append(target_path)

    return extracted_paths


def _download_to_temp_with_retries(
    url: str,
    dest_dir: Path,
    timeout: tuple[float, float] = (15.0, 60.0),
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> Path:
    """Stream an HTTP download to a temporary file with retry and HTML guard."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        tmp_path: Path | None = None
        try:
            logger.info("Downloading %s (attempt %d/%d)...", url, attempt, max_retries)
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise DatasetAcquisitionError(
                        f"Expected archive from {url}, received HTML content-type: {content_type}"
                    )

                with tempfile.NamedTemporaryFile(
                    dir=dest_dir, prefix=".download_", suffix=".tmp", delete=False
                ) as tmp_fh:
                    tmp_path = Path(tmp_fh.name)
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            tmp_fh.write(chunk)

            if not is_valid_zip_archive(tmp_path):
                raise DatasetAcquisitionError(
                    f"Downloaded payload from {url} failed ZIP archive validation."
                )
            return tmp_path
        except (requests.RequestException, DatasetAcquisitionError) as exc:
            last_error = exc
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            logger.warning("Download attempt %d failed: %s", attempt, exc)
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)

    raise DatasetAcquisitionError(
        f"Failed to acquire valid archive from {url} after {max_retries} attempts: {last_error}"
    )


def _write_manifest(
    manifest_path: Path,
    dataset_cfg: dict[str, Any],
    actual_download_url: str,
    archive_path: Path,
    dataset_path: Path,
    archive_sha256: str,
    dataset_sha256: str,
    status: str,
    download_timestamp_utc: str,
) -> None:
    """Write dataset provenance and integrity metadata to JSON."""
    manifest = {
        "dataset_name": dataset_cfg.get("name", "Metro Interstate Traffic Volume"),
        "dataset_id": dataset_cfg.get("dataset_id", 492),
        "creator": dataset_cfg.get("creator", "John Hogue"),
        "publication_year": dataset_cfg.get("publication_year", 2019),
        "official_source_url": dataset_cfg.get(
            "source_url",
            "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume",
        ),
        "actual_download_url": actual_download_url,
        "download_timestamp_utc": download_timestamp_utc,
        "doi": dataset_cfg.get("doi", "10.24432/C5X60B"),
        "license": dataset_cfg.get(
            "license", "Creative Commons Attribution 4.0 International (CC BY 4.0)"
        ),
        "citation": (
            "Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B."
        ),
        "files": {
            "archive": {
                "filename": archive_path.name,
                "size_bytes": archive_path.stat().st_size,
                "sha256": archive_sha256,
            },
            "dataset": {
                "filename": dataset_path.name,
                "size_bytes": dataset_path.stat().st_size,
                "sha256": dataset_sha256,
            },
        },
        "acquisition_status": status,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


def acquire_dataset(
    config_path: str | Path = "configs/default.yaml",
    raw_dir: str | Path | None = None,
    archive_url: str | None = None,
    force: bool = False,
    timeout: tuple[float, float] = (15.0, 60.0),
    max_retries: int = 3,
) -> AcquisitionResult:
    """Download, verify, extract, and record provenance for Metro Interstate Traffic Volume."""
    cfg = load_config(config_path)
    dataset_cfg = cfg["dataset"]
    target_dir = resolve_project_path(raw_dir or cfg["paths"]["data_raw"])
    target_dir.mkdir(parents=True, exist_ok=True)

    url = archive_url or dataset_cfg["archive_url"]
    archive_name = dataset_cfg.get("archive_filename", "metro+interstate+traffic+volume.zip")
    dataset_name = dataset_cfg.get("expected_filename", "Metro_Interstate_Traffic_Volume.csv.gz")

    archive_path = target_dir / archive_name
    dataset_path = target_dir / dataset_name
    manifest_path = target_dir / "dataset_manifest.json"

    # Idempotency check: avoid overwriting valid existing source files unless forced
    if not force and dataset_path.is_file() and is_valid_gzip_file(dataset_path):
        dataset_sha = compute_sha256(dataset_path)
        archive_valid = archive_path.is_file() and is_valid_zip_archive(archive_path)
        archive_sha = compute_sha256(archive_path) if archive_valid else "not_present"

        manifest_matches = False
        existing_timestamp = datetime.now(UTC).isoformat()
        if manifest_path.is_file():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                recorded_sha = existing.get("files", {}).get("dataset", {}).get("sha256")
                existing_timestamp = existing.get("download_timestamp_utc", existing_timestamp)
                manifest_matches = recorded_sha == dataset_sha
            except (json.JSONDecodeError, OSError):
                manifest_matches = False

        if manifest_matches or not manifest_path.is_file():
            status = "verified_existing"
            if not manifest_path.is_file():
                _write_manifest(
                    manifest_path=manifest_path,
                    dataset_cfg=dataset_cfg,
                    actual_download_url=url,
                    archive_path=archive_path if archive_valid else dataset_path,
                    dataset_path=dataset_path,
                    archive_sha256=archive_sha,
                    dataset_sha256=dataset_sha,
                    status=status,
                    download_timestamp_utc=existing_timestamp,
                )
            logger.info("Existing valid dataset verified at %s (SHA-256: %s)", dataset_path, dataset_sha)
            return AcquisitionResult(
                status=status,
                archive_path=archive_path,
                dataset_path=dataset_path,
                manifest_path=manifest_path,
                dataset_sha256=dataset_sha,
                archive_sha256=archive_sha,
            )

    tmp_zip = _download_to_temp_with_retries(
        url=url,
        dest_dir=target_dir,
        timeout=timeout,
        max_retries=max_retries,
    )
    os.replace(tmp_zip, archive_path)
    extracted = safe_extract_zip(archive_path, target_dir)
    logger.info("Extracted %d file(s) from %s", len(extracted), archive_path.name)

    if not dataset_path.is_file() or not is_valid_gzip_file(dataset_path):
        raise DatasetAcquisitionError(
            f"Expected compressed dataset {dataset_name} missing or invalid after extraction."
        )

    archive_sha = compute_sha256(archive_path)
    dataset_sha = compute_sha256(dataset_path)
    timestamp = datetime.now(UTC).isoformat()

    _write_manifest(
        manifest_path=manifest_path,
        dataset_cfg=dataset_cfg,
        actual_download_url=url,
        archive_path=archive_path,
        dataset_path=dataset_path,
        archive_sha256=archive_sha,
        dataset_sha256=dataset_sha,
        status="acquired",
        download_timestamp_utc=timestamp,
    )

    logger.info("Dataset acquired cleanly: %s (SHA-256: %s)", dataset_path, dataset_sha)
    return AcquisitionResult(
        status="acquired",
        archive_path=archive_path,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
        dataset_sha256=dataset_sha,
        archive_sha256=archive_sha,
    )
