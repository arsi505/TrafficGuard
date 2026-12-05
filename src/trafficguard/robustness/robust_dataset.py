"""Robust PyTorch Dataset and DataLoader wrapper over D3 prepared partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from trafficguard.data.dataset import TrafficGuardWindowDataset, resolve_pin_memory
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.robustness.scenarios import (
    OutageScenario,
    generate_evaluation_masks,
    generate_training_mask_for_sample,
    get_scenario,
    resolve_scenario_id,
)
from trafficguard.robustness.simulator import simulate_batch_vectorized, simulate_window
from trafficguard.utils.config import load_config, resolve_project_path


class TrafficGuardRobustDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Epoch-aware and evaluation-reproducible PyTorch Dataset for V1-V4."""

    def __init__(
        self,
        base_dataset: TrafficGuardWindowDataset,
        split: str,
        version: str,
        mode: str,
        scaler: TrafficVolumeScaler,
        fallback_lookup: HistoricalFallbackLookup,
        experiment_seed: int = 42,
        eval_seed: int = 2026,
        scenario_id: str = "clean",
        pattern: str | None = None,
        missing_count: int | None = None,
        clean_probability: float = 0.20,
        epoch: int = 0,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(
                f"Unsupported split {split!r}; expected 'train', 'validation', or 'test'."
            )
        if mode not in {"train", "eval"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'train' or 'eval'.")

        self.base_dataset = base_dataset
        self.split = split
        self.version = version
        self.spec = get_version_spec(version)
        self.mode = mode
        self.scaler = scaler
        self.fallback_lookup = fallback_lookup
        self.experiment_seed = int(experiment_seed)
        self.eval_seed = int(eval_seed)
        self.clean_probability = float(clean_probability)
        self.epoch = int(epoch)

        if pattern is not None and missing_count is not None:
            resolved_sid = resolve_scenario_id(pattern, missing_count)
        else:
            resolved_sid = scenario_id
        self.eval_scenario: OutageScenario = get_scenario(resolved_sid)

        self.sequence_length = int(base_dataset.X.shape[1])
        self.sample_ids = base_dataset.sample_ids
        self.traffic_raw = base_dataset.traffic_raw
        self.calendar_tensor = base_dataset.X[:, :, 1:].numpy().astype(np.float32, copy=True)
        self.y = base_dataset.y
        self.y_raw = base_dataset.y_raw
        self.target_timestamps = base_dataset.target_timestamps
        self.window_start_timestamps = base_dataset.window_start_timestamps

        self.fallback_matrix = self.fallback_lookup.precompute_window_fallbacks(
            self.window_start_timestamps,
            sequence_length=self.sequence_length,
        )

        self._scenario_ids: list[str] = []
        self._masks: np.ndarray = np.empty((0, self.sequence_length), dtype=np.uint8)
        self._X_tensor: torch.Tensor = torch.empty(
            (0, self.sequence_length, self.spec.num_features), dtype=torch.float32
        )

        self._rebuild_for_current_state()

    @classmethod
    def from_config(
        cls,
        split: str,
        version: str,
        mode: str = "eval",
        config_path: str | Path = "configs/default.yaml",
        experiment_seed: int | None = None,
        eval_seed: int | None = None,
        scenario_id: str = "clean",
        pattern: str | None = None,
        missing_count: int | None = None,
        epoch: int = 0,
    ) -> TrafficGuardRobustDataset:
        """Construct a robust dataset directly from centralized YAML configuration."""
        cfg = load_config(config_path)
        processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
        split_file_map = {
            "train": "train.npz",
            "validation": "validation.npz",
            "test": "test.npz",
        }
        if split not in split_file_map:
            raise ValueError(f"Unsupported split {split!r}.")

        seq_len = int(cfg["forecasting"]["sequence_length"])
        base_ds = TrafficGuardWindowDataset(
            processed_dir / split_file_map[split],
            expected_sequence_length=seq_len,
            expected_num_features=7,
        )
        scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
        fallback_lookup = HistoricalFallbackLookup.from_json(
            processed_dir / "historical_profiles.json"
        )

        rob_cfg = cfg.get("robustness", {})
        exp_seed = (
            int(experiment_seed)
            if experiment_seed is not None
            else int(cfg["training"]["random_seeds"][0])
        )
        ev_seed = (
            int(eval_seed) if eval_seed is not None else int(rob_cfg.get("evaluation_seed", 2026))
        )
        clean_prob = float(rob_cfg.get("training_clean_probability", 0.20))

        return cls(
            base_dataset=base_ds,
            split=split,
            version=version,
            mode=mode,
            scaler=scaler,
            fallback_lookup=fallback_lookup,
            experiment_seed=exp_seed,
            eval_seed=ev_seed,
            scenario_id=scenario_id,
            pattern=pattern,
            missing_count=missing_count,
            clean_probability=clean_prob,
            epoch=epoch,
        )

    def _rebuild_for_current_state(self) -> None:
        """Materialize deterministic CPU tensors for the active epoch or evaluation scenario."""
        n = len(self.base_dataset)
        L = self.sequence_length

        if self.mode == "train":
            if not self.spec.mixed_outage_training:
                # V1 clean-only training
                masks = np.ones((n, L), dtype=np.uint8)
                scenario_ids = ["clean"] * n
            else:
                masks = np.empty((n, L), dtype=np.uint8)
                scenario_ids = []
                for idx, sid in enumerate(self.sample_ids):
                    sc, mask = generate_training_mask_for_sample(
                        experiment_seed=self.experiment_seed,
                        epoch=self.epoch,
                        sample_id=int(sid),
                        sequence_length=L,
                        clean_probability=self.clean_probability,
                    )
                    masks[idx] = mask
                    scenario_ids.append(sc.scenario_id)
        else:
            # Evaluation mode: V1-V4 all evaluate under the same fixed scenario & mask
            masks = generate_evaluation_masks(
                partition=self.split,
                sample_ids=self.sample_ids,
                scenario=self.eval_scenario,
                eval_seed=self.eval_seed,
                sequence_length=L,
            )
            scenario_ids = [self.eval_scenario.scenario_id] * n

        model_inputs, _, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=self.traffic_raw,
            calendar_tensor=self.calendar_tensor,
            masks=masks,
            fallback_matrix=self.fallback_matrix,
            scaler=self.scaler,
            version=self.version,
        )
        self._scenario_ids = scenario_ids
        self._masks = masks
        self._X_tensor = torch.from_numpy(model_inputs)

    def set_epoch(self, epoch: int) -> None:
        """Update training epoch and deterministically refresh mixed-outage corruption."""
        new_epoch = int(epoch)
        if new_epoch == self.epoch:
            return
        self.epoch = new_epoch
        if self.mode == "train" and self.spec.mixed_outage_training:
            self._rebuild_for_current_state()

    @property
    def observation_masks(self) -> np.ndarray:
        """Return read-only copy of the active (N, L) uint8 observation masks."""
        return self._masks.copy()

    @property
    def scenario_ids(self) -> list[str]:
        """Return per-sample scenario identifiers for the active state."""
        return list(self._scenario_ids)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ONLY model-ready inputs and normalized targets (never hidden metadata)."""
        return self._X_tensor[idx], self.y[idx]

    def get_sample_details(self, idx: int) -> dict[str, Any]:
        """Retrieve evaluation/visualization metadata for sample idx without leaking into __getitem__."""
        sid = self._scenario_ids[idx]
        scenario = get_scenario(sid)
        sim = simulate_window(
            traffic_raw=self.traffic_raw[idx],
            calendar_features=self.calendar_tensor[idx],
            window_start_timestamp=self.window_start_timestamps[idx],
            target_normalized=self.y[idx].numpy(),
            target_raw=float(self.y_raw[idx, 0]),
            target_timestamp=str(self.target_timestamps[idx]),
            observation_mask=self._masks[idx],
            scenario=scenario,
            version=self.version,
            scaler=self.scaler,
            fallback_lookup=self.fallback_lookup,
        )
        return {
            "sample_id": int(self.sample_ids[idx]),
            "split": self.split,
            "version": self.version,
            "mode": self.mode,
            "epoch": self.epoch,
            "scenario_id": sim.scenario_id,
            "pattern": sim.pattern,
            "missing_count": sim.missing_count,
            "target_timestamp": sim.target_timestamp,
            "window_start_timestamp": str(self.window_start_timestamps[idx]),
            "y_normalized": float(sim.target_normalized[0]),
            "y_raw": sim.target_raw,
            "clean_traffic_raw": sim.clean_traffic_raw,
            "corrupted_traffic_raw": sim.corrupted_traffic_raw,
            "imputed_traffic_raw": sim.imputed_traffic_raw,
            "observation_mask": sim.observation_mask,
            "raw_staleness": sim.raw_staleness,
            "normalized_staleness": sim.normalized_staleness,
            "model_input": sim.model_input,
        }


def create_robust_dataloader(
    dataset: TrafficGuardRobustDataset,
    batch_size: int = 128,
    shuffle: bool | None = None,
    num_workers: int = 0,
    device: str = "auto",
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a DataLoader with deterministic eval ordering and safe Windows defaults."""
    if shuffle is None:
        use_shuffle = dataset.mode == "train"
    else:
        if dataset.mode == "eval" and shuffle:
            raise ValueError(
                "Evaluation DataLoader must preserve deterministic ordering (shuffle=False)."
            )
        use_shuffle = shuffle

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        num_workers=num_workers,
        pin_memory=resolve_pin_memory(device),
    )
