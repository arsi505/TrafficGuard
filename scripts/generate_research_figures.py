"""CLI entrypoint to generate all Phase D7 publication-quality research figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trafficguard.evaluation.visualization import generate_all_research_figures
from trafficguard.utils.config import configure_logging


def main() -> int:
    """Generate Groups A-H research figures and figure_manifest.json."""
    parser = argparse.ArgumentParser(description="Generate Phase D7 research figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    configure_logging()
    manifest = generate_all_research_figures(config_path=args.config)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
