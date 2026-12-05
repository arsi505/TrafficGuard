"""CLI script to acquire and verify the Metro Interstate Traffic Volume dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from trafficguard.data.download import acquire_dataset
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Download the official UCI dataset into data/raw/ and write its provenance manifest."""
    parser = argparse.ArgumentParser(description="Acquire Metro Interstate Traffic Volume dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration relative to project root.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if valid files already exist.",
    )
    args = parser.parse_args()

    configure_logging()
    result = acquire_dataset(config_path=args.config, force=args.force)
    print(f"Acquisition status: {result.status}")
    print(f"Archive path:       {result.archive_path}")
    print(f"Dataset path:       {result.dataset_path}")
    print(f"Dataset SHA-256:    {result.dataset_sha256}")
    print(f"Manifest path:      {result.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
