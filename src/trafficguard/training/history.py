"""Structured per-epoch training history persistence (CSV and JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

HISTORY_COLUMNS: tuple[str, ...] = (
    "epoch",
    "train_normalized_mse",
    "train_mae",
    "train_rmse",
    "val_mixed_normalized_mse",
    "val_mixed_mae",
    "val_mixed_rmse",
    "val_clean_mae",
    "val_clean_rmse",
    "learning_rate",
    "epoch_runtime_sec",
    "augmentation_time_sec",
    "train_compute_time_sec",
    "validation_time_sec",
    "is_best_checkpoint",
    "early_stopping_counter",
)


class TrainingHistory:
    """Collect and persist structured per-epoch training and validation metrics."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self.records: list[dict[str, Any]] = list(records) if records else []

    def append(self, record: dict[str, Any]) -> None:
        """Append one validated epoch record."""
        missing = [col for col in HISTORY_COLUMNS if col not in record]
        if missing:
            raise ValueError(f"Epoch history record missing required columns: {missing}")
        self.records.append(dict(record))

    def to_dataframe(self) -> pd.DataFrame:
        """Convert history records into a pandas DataFrame with stable column order."""
        if not self.records:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
        return pd.DataFrame(self.records, columns=list(HISTORY_COLUMNS))

    def save(self, output_dir: str | Path) -> tuple[Path, Path]:
        """Save both CSV and JSON history artifacts."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "history.csv"
        json_path = out_dir / "history.json"
        self.to_dataframe().to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        return csv_path, json_path
