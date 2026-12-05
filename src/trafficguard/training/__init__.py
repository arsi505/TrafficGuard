"""TrafficGuard production training, validation protocol, checkpointing, and lifecycle package."""

from trafficguard.training.checkpointing import (
    atomic_torch_save,
    capture_rng_states,
    load_verified_checkpoint,
    restore_rng_states,
)
from trafficguard.training.device import resolve_device
from trafficguard.training.early_stopping import EarlyStopping
from trafficguard.training.experiment import (
    RunManifest,
    build_run_identity,
    generate_experiment_registry,
    resolve_checkpoint_dir,
)
from trafficguard.training.history import HISTORY_COLUMNS, TrainingHistory
from trafficguard.training.trainer import train_single_experiment
from trafficguard.training.validation import SharedValidationProtocol

__all__ = [
    "EarlyStopping",
    "HISTORY_COLUMNS",
    "RunManifest",
    "SharedValidationProtocol",
    "TrainingHistory",
    "atomic_torch_save",
    "build_run_identity",
    "capture_rng_states",
    "generate_experiment_registry",
    "load_verified_checkpoint",
    "resolve_checkpoint_dir",
    "resolve_device",
    "restore_rng_states",
    "train_single_experiment",
]
