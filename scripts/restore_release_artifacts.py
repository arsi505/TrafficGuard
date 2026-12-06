"""Safe, checksum-verified restoration of TrafficGuard pretrained release artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from trafficguard.data.download import compute_sha256
from trafficguard.utils.config import get_project_root, resolve_project_path


def _validate_safe_member(member_name: str, target_root: Path) -> Path:
    """Ensure ZIP archive member is relative, non-traversal, and resolves inside target_root."""
    posix = PurePosixPath(member_name)
    if posix.is_absolute() or ".." in posix.parts or ":" in member_name:
        raise ValueError(f"Unsafe ZIP member path rejected: {member_name!r}")
    dest = (target_root / Path(*posix.parts)).resolve()
    root_resolved = target_root.resolve()
    try:
        dest.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"ZIP member escapes project root: {member_name!r}") from exc
    return dest


def restore_from_archive(
    archive_path: str | Path,
    manifest_path: str | Path = "releases/artifact_manifest.json",
    target_root: str | Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Verify ZIP SHA-256, prevent traversal/silent overwrites, and extract verified artifacts."""
    root = Path(target_root).resolve() if target_root is not None else get_project_root()
    man_file = resolve_project_path(manifest_path, root)
    if not man_file.is_file():
        raise FileNotFoundError(f"Release manifest not found: {man_file}")
    manifest = json.loads(man_file.read_text(encoding="utf-8"))

    arch = Path(archive_path).resolve()
    if not arch.is_file():
        raise FileNotFoundError(f"Release archive not found: {arch}")

    pkg_spec = manifest.get("packages", {}).get(arch.name)
    if pkg_spec is None:
        # Fall back to single package entry if filename was renamed locally
        packages = list(manifest.get("packages", {}).values())
        if len(packages) != 1:
            raise KeyError(f"Package {arch.name!r} not found in {man_file}.")
        pkg_spec = packages[0]

    actual_zip_sha = compute_sha256(arch)
    expected_zip_sha = pkg_spec["sha256"]
    if actual_zip_sha != expected_zip_sha:
        raise ValueError(
            f"Archive SHA-256 mismatch for {arch.name}: expected {expected_zip_sha}, got {actual_zip_sha}."
        )

    expected_files = {entry["relative_path"]: entry["sha256"] for entry in pkg_spec["files"]}
    preserved: list[str] = []
    conflicts: list[str] = []
    to_extract: list[str] = []

    with zipfile.ZipFile(arch, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Reject symlinks (POSIX mode 0120000 in upper 16 bits of external_attr)
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Symlink entry rejected in archive: {info.filename!r}")
            dest = _validate_safe_member(info.filename, root)
            norm_rel = info.filename.replace("\\", "/")
            if norm_rel not in expected_files:
                raise ValueError(f"Unexpected file not listed in manifest: {norm_rel!r}")

            if dest.is_file():
                existing_sha = compute_sha256(dest)
                if existing_sha == expected_files[norm_rel]:
                    preserved.append(norm_rel)
                elif overwrite:
                    to_extract.append(norm_rel)
                else:
                    conflicts.append(norm_rel)
            else:
                to_extract.append(norm_rel)

        if conflicts:
            raise FileExistsError(
                f"Existing files differ from release checksums ({len(conflicts)} conflicts, e.g. "
                f"{conflicts[:3]}). Re-run with --overwrite only if intentional replacement is desired."
            )

        extracted: list[str] = []
        if not dry_run:
            for rel in to_extract:
                dest = _validate_safe_member(rel, root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(rel, "r") as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_sha = compute_sha256(dest)
                if extracted_sha != expected_files[rel]:
                    raise ValueError(f"Post-extraction SHA-256 mismatch for {rel}.")
                extracted.append(rel)

    return {
        "dry_run": dry_run,
        "archive": str(arch),
        "archive_sha256": actual_zip_sha,
        "preserved_matching": len(preserved),
        "extracted_count": len(to_extract) if dry_run else len(extracted),
        "total_manifest_files": len(expected_files),
    }


def download_and_restore(
    url: str,
    manifest_path: str | Path = "releases/artifact_manifest.json",
    target_root: str | Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download a published release ZIP to a temporary file, verify SHA-256, and restore."""
    if not url.startswith(("https://", "http://127.0.0.1")):
        raise ValueError("Download URL must use https:// (or local http://127.0.0.1 for testing).")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_zip = Path(tmp_dir) / Path(url.split("?")[0]).name
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        return restore_from_archive(
            archive_path=tmp_zip,
            manifest_path=manifest_path,
            target_root=target_root,
            dry_run=dry_run,
            overwrite=overwrite,
        )


def main() -> int:
    """CLI entrypoint for restoring TrafficGuard pretrained release artifacts."""
    parser = argparse.ArgumentParser(
        description="Safely restore verified TrafficGuard pretrained artifacts."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", type=Path, help="Path to local trafficguard-pretrained ZIP.")
    src.add_argument("--url", type=str, help="HTTPS URL of published release asset.")
    parser.add_argument("--manifest", type=Path, default=Path("releases/artifact_manifest.json"))
    parser.add_argument("--target-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.archive is not None:
        res = restore_from_archive(
            archive_path=args.archive,
            manifest_path=args.manifest,
            target_root=args.target_root,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    else:
        res = download_and_restore(
            url=args.url,
            manifest_path=args.manifest,
            target_root=args.target_root,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
