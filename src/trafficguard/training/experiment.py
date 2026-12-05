"""Experiment lifecycle identity, manifest tracking, and D7 registry planner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trafficguard.models.factory import SUPPORTED_ARCHITECTURES, SUPPORTED_VERSIONS
from trafficguard.robustness.scenarios import SCENARIO_REGISTRY
from trafficguard.utils.config import get_project_root, load_config, resolve_project_path

VALID_STATUSES: frozenset[str] = frozenset(
    {"pending", "running", "completed", "failed", "interrupted"}
)


def compute_config_fingerprint(resolved_config: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of scientific training/model configuration."""
    canonical = json.dumps(resolved_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_run_identity(
    architecture: str,
    version: str,
    seed: int,
    mode: str,
    resolved_config: dict[str, Any],
    preprocessing_fingerprint: str,
    validation_protocol_fingerprint: str,
) -> dict[str, str]:
    """Build deterministic unique scientific run ID and relative paths."""
    if mode not in {"pilot", "production"}:
        raise ValueError(f"Run mode must be 'pilot' or 'production'; got {mode!r}.")
    arch_key = architecture.strip().lower()
    ver_key = version.strip().upper()
    cfg_fp = compute_config_fingerprint(
        {
            "architecture": arch_key,
            "version": ver_key,
            "seed": int(seed),
            "mode": mode,
            "training": resolved_config.get("training", {}),
            "model": resolved_config.get("models", {}).get(arch_key, {}),
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "validation_protocol_fingerprint": validation_protocol_fingerprint,
        }
    )
    run_id = f"{mode}_{arch_key}_{ver_key.lower()}_seed{int(seed)}_{cfg_fp[:8]}"
    return {
        "run_id": run_id,
        "config_fingerprint": cfg_fp,
        "preprocessing_fingerprint": preprocessing_fingerprint,
        "validation_protocol_fingerprint": validation_protocol_fingerprint,
    }


def resolve_checkpoint_dir(
    architecture: str,
    version: str,
    seed: int,
    mode: str = "production",
    checkpoints_root: str | Path | None = None,
) -> Path:
    """Resolve isolated checkpoint directory separating pilot and production runs."""
    if mode not in {"pilot", "production"}:
        raise ValueError(f"mode must be 'pilot' or 'production'; got {mode!r}.")
    base = (
        resolve_project_path(checkpoints_root)
        if checkpoints_root is not None
        else resolve_project_path("checkpoints")
    )
    return (
        base / mode / architecture.strip().lower() / version.strip().upper() / f"seed_{int(seed)}"
    )


@dataclass
class RunManifest:
    """Serializable run-lifecycle manifest persisted in each run's checkpoint directory."""

    run_id: str
    mode: str
    architecture: str
    version: str
    seed: int
    status: str
    config_fingerprint: str
    preprocessing_fingerprint: str
    validation_protocol_fingerprint: str
    device_requested: str
    device_resolved: str
    checkpoint_dir: str
    best_checkpoint_path: str
    latest_checkpoint_path: str
    history_csv_path: str
    history_json_path: str
    started_at_utc: str
    updated_at_utc: str
    ended_at_utc: str | None = None
    total_runtime_sec: float = 0.0
    completed_epochs: int = 0
    best_epoch: int | None = None
    best_val_mixed_mae: float | None = None
    best_val_clean_mae: float | None = None
    early_stopped: bool = False
    stopping_reason: str | None = None
    failure_reason: str | None = None
    max_cuda_allocated_mb: float | None = None
    max_cuda_reserved_mb: float | None = None

    def save(self, manifest_path: str | Path) -> Path:
        """Persist run manifest JSON."""
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid run status {self.status!r}.")
        self.updated_at_utc = datetime.now(UTC).isoformat()
        out = Path(manifest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, manifest_path: str | Path) -> RunManifest:
        """Load run manifest JSON."""
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        return cls(**payload)


def to_project_relative(path: Path, project_root: Path | None = None) -> str:
    """Convert a path under project_root to a portable forward-slash relative path."""
    root = project_root if project_root is not None else get_project_root()
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def generate_experiment_registry(
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the complete 36-neural + 8-baseline D7 experiment plan registry."""
    cfg = load_config(config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics"])

    prep_fp = json.loads(
        (processed_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )["scientific_fingerprint_sha256"]

    val_manifest_path = metrics_dir / "validation_protocol_manifest.json"
    if val_manifest_path.is_file():
        val_fp = json.loads(val_manifest_path.read_text(encoding="utf-8"))["protocol_fingerprint"]
    else:
        val_fp = "pending_validation_protocol_generation"

    seeds = [int(s) for s in cfg["training"]["random_seeds"]]

    neural_runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for arch in SUPPORTED_ARCHITECTURES:
        for ver in SUPPORTED_VERSIONS:
            for seed in seeds:
                ident = build_run_identity(
                    architecture=arch,
                    version=ver,
                    seed=seed,
                    mode="production",
                    resolved_config=cfg,
                    preprocessing_fingerprint=prep_fp,
                    validation_protocol_fingerprint=val_fp,
                )
                rid = ident["run_id"]
                if rid in seen_ids:
                    raise AssertionError(f"Duplicate neural run_id generated: {rid}")
                seen_ids.add(rid)
                ckpt_dir = resolve_checkpoint_dir(arch, ver, seed, mode="production")
                neural_runs.append(
                    {
                        **ident,
                        "architecture": arch,
                        "version": ver.upper(),
                        "seed": seed,
                        "checkpoint_dir": to_project_relative(ckpt_dir),
                        "status": "pending",
                    }
                )

    baseline_runs: list[dict[str, Any]] = [
        {
            "run_id": "baseline_persistence",
            "baseline": "persistence",
            "variant": "V1_mask_aware",
            "seed": None,
            "requires_training": False,
        },
        {
            "run_id": "baseline_seasonal_average",
            "baseline": "seasonal_average",
            "variant": "training_profiles",
            "seed": None,
            "requires_training": False,
        },
    ]
    for variant, b_name in (("V1", "xgboost_standard"), ("V4", "xgboost_robust")):
        for seed in seeds:
            rid = f"baseline_{b_name}_seed{seed}"
            if rid in seen_ids:
                raise AssertionError(f"Duplicate baseline run_id generated: {rid}")
            seen_ids.add(rid)
            baseline_runs.append(
                {
                    "run_id": rid,
                    "baseline": b_name,
                    "variant": variant,
                    "seed": seed,
                    "requires_training": True,
                }
            )

    primary_scenarios = [sc.scenario_id for sc in SCENARIO_REGISTRY.values() if not sc.is_held_out]
    held_out_scenarios = [sc.scenario_id for sc in SCENARIO_REGISTRY.values() if sc.is_held_out]
    n_neural = len(neural_runs)
    n_base = len(baseline_runs)
    n_prim = len(primary_scenarios)
    n_held = len(held_out_scenarios)
    n_total_sc = len(SCENARIO_REGISTRY)

    registry = {
        "phase": "D7_plan_generated_in_D6",
        "preprocessing_fingerprint": prep_fp,
        "validation_protocol_fingerprint": val_fp,
        "counts": {
            "neural_runs": n_neural,
            "baseline_definitions": n_base,
            "primary_scenarios": n_prim,
            "held_out_scenarios": n_held,
            "total_scenarios": n_total_sc,
            "neural_primary_evaluations": n_neural * n_prim,
            "neural_held_out_evaluations": n_neural * n_held,
            "neural_total_evaluations": n_neural * n_total_sc,
            "baseline_total_evaluations": n_base * n_total_sc,
        },
        "neural_runs": neural_runs,
        "baseline_runs": baseline_runs,
        "primary_scenarios": primary_scenarios,
        "held_out_scenarios": held_out_scenarios,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    return registry
