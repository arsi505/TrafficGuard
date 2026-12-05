"""Shared fixed mixed-scenario validation protocol across V1-V4 and all architectures."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from trafficguard.data.dataset import TrafficGuardWindowDataset, resolve_pin_memory
from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.robustness.imputation import HistoricalFallbackLookup
from trafficguard.robustness.patterns import (
    PRINCIPAL_OUTAGE_PATTERNS,
    SUPPORTED_MISSING_COUNTS,
    derive_rng,
    generate_outage_mask,
)
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.robustness.scenarios import (
    SCENARIO_REGISTRY,
    mask_array_sha256,
    resolve_scenario_id,
)
from trafficguard.robustness.simulator import simulate_batch_vectorized
from trafficguard.utils.config import load_config, resolve_project_path


class SharedValidationProtocol:
    """Deterministic, fixed validation corruption & clean evaluation datasets for V1-V4."""

    def __init__(
        self,
        val_base: TrafficGuardWindowDataset,
        scaler: TrafficVolumeScaler,
        fallback_lookup: HistoricalFallbackLookup,
        preprocessing_fingerprint: str,
        validation_protocol_seed: int = 202606,
        eval_mask_seed: int = 2026,
        clean_probability: float = 0.20,
    ) -> None:
        self.val_base = val_base
        self.scaler = scaler
        self.fallback_lookup = fallback_lookup
        self.preprocessing_fingerprint = preprocessing_fingerprint
        self.validation_protocol_seed = int(validation_protocol_seed)
        self.eval_mask_seed = int(eval_mask_seed)
        self.clean_probability = float(clean_probability)

        self.sample_ids = val_base.sample_ids
        self.sequence_length = int(val_base.X.shape[1])
        self.n_samples = len(val_base)
        self.y_tensor = val_base.y
        self.y_raw = val_base.y_raw
        self.target_timestamps = val_base.target_timestamps

        calendar_tensor = val_base.X[:, :, 1:].numpy().astype(np.float32, copy=True)
        fallback_matrix = fallback_lookup.precompute_window_fallbacks(
            val_base.window_start_timestamps,
            sequence_length=self.sequence_length,
        )

        # Assign fixed principal scenarios (~20% clean / ~80% uniform principal outages)
        assigned_sids: list[str] = []
        mixed_masks = np.empty((self.n_samples, self.sequence_length), dtype=np.uint8)
        for idx, sample_id in enumerate(self.sample_ids):
            assign_rng = derive_rng(
                "val_protocol_assign",
                self.validation_protocol_seed,
                int(sample_id),
                f"clean={self.clean_probability}",
            )
            if float(assign_rng.random()) < self.clean_probability:
                sid = "clean"
            else:
                pat = PRINCIPAL_OUTAGE_PATTERNS[
                    int(assign_rng.integers(0, len(PRINCIPAL_OUTAGE_PATTERNS)))
                ]
                sev = SUPPORTED_MISSING_COUNTS[
                    int(assign_rng.integers(0, len(SUPPORTED_MISSING_COUNTS)))
                ]
                sid = resolve_scenario_id(pat, int(sev))

            scenario = SCENARIO_REGISTRY[sid]
            if scenario.is_held_out:
                raise AssertionError("Held-out scenario cannot enter shared validation protocol.")

            mask_rng = derive_rng(
                "eval_mask",
                self.eval_mask_seed,
                "validation",
                int(sample_id),
                scenario.scenario_id,
                scenario.pattern,
                scenario.missing_count,
            )
            mixed_masks[idx] = generate_outage_mask(
                pattern=scenario.pattern,
                missing_count=scenario.missing_count,
                sequence_length=self.sequence_length,
                rng=mask_rng,
            )
            assigned_sids.append(sid)

        self.assigned_scenario_ids = assigned_sids
        self.mixed_masks = mixed_masks
        self.clean_masks = np.ones((self.n_samples, self.sequence_length), dtype=np.uint8)

        # Build canonical V4 (9-channel) arrays; V1/V2 slice :7 and V3 slices :8 for exact parity
        x_mixed_v4, imputed_mixed, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=val_base.traffic_raw,
            calendar_tensor=calendar_tensor,
            masks=mixed_masks,
            fallback_matrix=fallback_matrix,
            scaler=scaler,
            version="V4",
        )
        x_clean_v4, _, _, _ = simulate_batch_vectorized(
            traffic_raw_matrix=val_base.traffic_raw,
            calendar_tensor=calendar_tensor,
            masks=self.clean_masks,
            fallback_matrix=fallback_matrix,
            scaler=scaler,
            version="V4",
        )

        self.mixed_v4_tensor = torch.from_numpy(x_mixed_v4)
        self.clean_v4_tensor = torch.from_numpy(x_clean_v4)
        self.imputed_mixed_traffic = imputed_mixed

        self.mixed_masks_sha256 = mask_array_sha256(mixed_masks)
        fp_material = json.dumps(
            {
                "preprocessing_fingerprint": self.preprocessing_fingerprint,
                "validation_protocol_seed": self.validation_protocol_seed,
                "eval_mask_seed": self.eval_mask_seed,
                "clean_probability": self.clean_probability,
                "mixed_masks_sha256": self.mixed_masks_sha256,
            },
            sort_keys=True,
        ).encode("utf-8")
        self.protocol_fingerprint = hashlib.sha256(fp_material).hexdigest()

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/default.yaml",
    ) -> SharedValidationProtocol:
        """Construct the shared validation protocol directly from project configuration."""
        cfg = load_config(config_path)
        processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
        seq_len = int(cfg["forecasting"]["sequence_length"])
        val_base = TrafficGuardWindowDataset(
            processed_dir / "validation.npz",
            expected_sequence_length=seq_len,
            expected_num_features=7,
        )
        scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")
        fallback = HistoricalFallbackLookup.from_json(processed_dir / "historical_profiles.json")
        prep_fp = json.loads(
            (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
        )["scientific_fingerprint_sha256"]
        rob_cfg = cfg.get("robustness", {})
        train_cfg = cfg.get("training", {})

        return cls(
            val_base=val_base,
            scaler=scaler,
            fallback_lookup=fallback,
            preprocessing_fingerprint=prep_fp,
            validation_protocol_seed=int(train_cfg.get("validation_protocol_seed", 202606)),
            eval_mask_seed=int(rob_cfg.get("evaluation_seed", 2026)),
            clean_probability=float(rob_cfg.get("training_clean_probability", 0.20)),
        )

    def get_tensor_dataset(self, version: str, regime: str = "mixed") -> TensorDataset:
        """Return cached (X, y) TensorDataset for version V1-V4 and regime ('mixed' or 'clean')."""
        spec = get_version_spec(version.strip().upper())
        base_tensor = self.mixed_v4_tensor if regime == "mixed" else self.clean_v4_tensor
        if regime not in {"mixed", "clean"}:
            raise ValueError(
                f"Unsupported validation regime {regime!r}; expected 'mixed' or 'clean'."
            )
        return TensorDataset(base_tensor[:, :, : spec.num_features], self.y_tensor)

    def create_dataloader(
        self,
        version: str,
        regime: str = "mixed",
        batch_size: int = 128,
        device: str = "auto",
    ) -> DataLoader[tuple[torch.Tensor, ...]]:
        """Create a deterministic (shuffle=False) DataLoader for shared validation."""
        ds = self.get_tensor_dataset(version=version, regime=regime)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=resolve_pin_memory(device),
        )

    def build_manifest(self) -> dict[str, Any]:
        """Build lightweight validation-protocol manifest (including scenario frequencies)."""
        counts = Counter(self.assigned_scenario_ids)
        clean_cnt = counts.get("clean", 0)
        return {
            "protocol_fingerprint": self.protocol_fingerprint,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "validation_protocol_seed": self.validation_protocol_seed,
            "eval_mask_seed": self.eval_mask_seed,
            "sample_count": self.n_samples,
            "sample_id_range": [int(self.sample_ids[0]), int(self.sample_ids[-1])],
            "expected_clean_probability": self.clean_probability,
            "observed_clean_count": clean_cnt,
            "observed_clean_proportion": round(clean_cnt / self.n_samples, 6),
            "observed_corrupted_count": self.n_samples - clean_cnt,
            "observed_corrupted_proportion": round(
                (self.n_samples - clean_cnt) / self.n_samples, 6
            ),
            "held_out_scenarios_included": 0,
            "mixed_masks_sha256": self.mixed_masks_sha256,
            "scenario_frequencies": dict(sorted(counts.items())),
            "feature_schemas": {
                ver: list(get_version_spec(ver).feature_names) for ver in ("V1", "V2", "V3", "V4")
            },
            "selection_criterion": "validation_mixed_mae (minimize; clean MAE is secondary diagnostic)",
            "assigned_scenario_ids": self.assigned_scenario_ids,
        }

    def save_manifest(self, path: str | Path) -> Path:
        """Persist validation protocol manifest JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.build_manifest(), indent=2), encoding="utf-8")
        return out
