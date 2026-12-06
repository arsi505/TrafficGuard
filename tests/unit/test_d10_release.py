"""Phase D10 release restoration safety, traversal guard, and README link tests."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pytest
from scripts.restore_release_artifacts import _validate_safe_member, restore_from_archive

from trafficguard.data.download import compute_sha256
from trafficguard.utils.config import get_project_root


def test_restore_rejects_zip_path_traversal(tmp_path: Path) -> None:
    """Path traversal or absolute ZIP member paths must be rejected."""
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        _validate_safe_member("../outside.txt", tmp_path)
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        _validate_safe_member("C:/Windows/win.ini", tmp_path)


def test_restore_conflict_protection_and_extraction(tmp_path: Path) -> None:
    """Restore verifies SHA-256, extracts cleanly, and blocks silent conflict overwrite."""
    demo_file = tmp_path / "src_demo.txt"
    demo_file.write_text("hello trafficguard", encoding="utf-8")
    zip_path = tmp_path / "demo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(demo_file, arcname="sub/demo.txt")

    man_path = tmp_path / "manifest.json"
    man_path.write_text(
        json.dumps(
            {
                "packages": {
                    "demo.zip": {
                        "sha256": compute_sha256(zip_path),
                        "files": [
                            {
                                "relative_path": "sub/demo.txt",
                                "sha256": compute_sha256(demo_file),
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    extract_root = tmp_path / "target"
    extract_root.mkdir()
    res = restore_from_archive(zip_path, manifest_path=man_path, target_root=extract_root)
    assert res["extracted_count"] == 1
    assert (extract_root / "sub" / "demo.txt").read_text(encoding="utf-8") == "hello trafficguard"

    # Mutate extracted file -> default overwrite=False must raise FileExistsError
    (extract_root / "sub" / "demo.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(FileExistsError):
        restore_from_archive(zip_path, manifest_path=man_path, target_root=extract_root)


def test_readme_relative_links_resolve() -> None:
    """All relative markdown links and image paths in README.md must exist on disk."""
    root = get_project_root()
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_text)
    for target in links:
        if target.startswith(("http://", "https://", "#")):
            continue
        clean = target.split("#")[0]
        assert (root / clean).exists(), f"Broken relative link in README.md: {target}"
