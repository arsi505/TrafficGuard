"""PyTorch Dataset and DataLoader factory for prepared TrafficGuard windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TrafficGuardWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset backed by prepared pickle-free NPZ partition archives."""

    REQUIRED_KEYS: tuple[str, ...] = (
        "X",
        "y",
        "y_raw",
        "traffic_raw",
        "target_timestamps",
        "window_start_timestamps",
        "window_end_timestamps",
    )

    def __init__(
        self,
        npz_path: str | Path,
        expected_sequence_length: int = 24,
        expected_num_features: int = 7,
    ) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Prepared dataset archive not found: {self.npz_path}")

        with np.load(self.npz_path, allow_pickle=False) as archive:
            missing = [k for k in self.REQUIRED_KEYS if k not in archive.files]
            if missing:
                raise ValueError(f"Archive {self.npz_path} missing required arrays: {missing}")

            x_arr = np.asarray(archive["X"], dtype=np.float32)
            y_arr = np.asarray(archive["y"], dtype=np.float32)
            y_raw_arr = np.asarray(archive["y_raw"], dtype=np.float32)
            traffic_raw_arr = np.asarray(archive["traffic_raw"], dtype=np.float32)
            target_ts = np.asarray(archive["target_timestamps"], dtype="datetime64[s]")
            start_ts = np.asarray(archive["window_start_timestamps"], dtype="datetime64[s]")
            end_ts = np.asarray(archive["window_end_timestamps"], dtype="datetime64[s]")

        if x_arr.ndim != 3 or x_arr.shape[1:] != (expected_sequence_length, expected_num_features):
            raise ValueError(
                f"Expected X shape (N, {expected_sequence_length}, {expected_num_features}); "
                f"got {x_arr.shape}"
            )
        n = x_arr.shape[0]
        if y_arr.shape != (n, 1) or y_raw_arr.shape != (n, 1):
            raise ValueError(f"Unexpected target shapes y={y_arr.shape}, y_raw={y_raw_arr.shape}")
        if traffic_raw_arr.shape != (n, expected_sequence_length):
            raise ValueError(f"Unexpected traffic_raw shape {traffic_raw_arr.shape}")
        if not (len(target_ts) == len(start_ts) == len(end_ts) == n):
            raise ValueError("Timestamp metadata lengths do not match sample count N.")
        if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all() and np.isfinite(y_raw_arr).all()):
            raise ValueError("Prepared arrays contain NaN or infinite values.")

        self.X = torch.from_numpy(x_arr)
        self.y = torch.from_numpy(y_arr)
        self.y_raw = y_raw_arr
        self.traffic_raw = traffic_raw_arr
        self.target_timestamps = target_ts
        self.window_start_timestamps = start_ts
        self.window_end_timestamps = end_ts
        self.sample_ids = np.arange(n, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    def get_record(self, idx: int) -> dict[str, Any]:
        """Retrieve deterministic sample ID, timestamps, and original traffic values."""
        return {
            "sample_id": int(self.sample_ids[idx]),
            "target_timestamp": str(self.target_timestamps[idx]),
            "window_start_timestamp": str(self.window_start_timestamps[idx]),
            "window_end_timestamp": str(self.window_end_timestamps[idx]),
            "y_normalized": float(self.y[idx, 0].item()),
            "y_raw": float(self.y_raw[idx, 0]),
            "traffic_raw": self.traffic_raw[idx].copy(),
        }


def resolve_pin_memory(device: str = "auto") -> bool:
    """Enable DataLoader pinned memory only when CUDA execution is selected and usable."""
    spec = device.strip().lower()
    if spec == "cpu":
        return False
    if spec == "cuda" or spec.startswith("cuda:") or spec == "auto":
        return bool(torch.cuda.is_available())
    raise ValueError(f"Unsupported device setting: {device!r}")


def create_dataloader(
    dataset: TrafficGuardWindowDataset,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
    device: str = "auto",
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a deterministic DataLoader honoring Windows num_workers=0 and CUDA pin_memory."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=resolve_pin_memory(device),
    )
