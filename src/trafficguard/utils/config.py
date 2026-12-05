"""Configuration and project-root path utilities for TrafficGuard."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Resolve the TrafficGuard repository root relative to this module."""
    return Path(__file__).resolve().parents[3]


def resolve_project_path(path: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a relative path against the project root without modifying absolute paths."""
    root = project_root if project_root is not None else get_project_root()
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (root / candidate)


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration resolved relative to the project root."""
    resolved = resolve_project_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in YAML configuration: {resolved}")
    return cfg


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured console logging for TrafficGuard scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("trafficguard")
