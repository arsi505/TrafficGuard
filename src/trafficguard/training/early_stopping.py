"""Early stopping controller preserving earliest best checkpoint on ties."""

from __future__ import annotations

from typing import Any


class EarlyStopping:
    """Monitor validation mixed-scenario MAE and trigger stopping after patience exhaustion."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "min",
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1; got {patience}.")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0; got {min_delta}.")
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max'; got {mode!r}.")

        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode

        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.best_clean_val_mae: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False
        self.stopping_reason: str | None = None

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(
        self,
        epoch: int,
        monitored_score: float,
        clean_val_mae: float | None = None,
    ) -> bool:
        """Update state with epoch metric and return True if this epoch is the new best."""
        if self._is_improvement(monitored_score):
            self.best_score = float(monitored_score)
            self.best_epoch = int(epoch)
            self.best_clean_val_mae = float(clean_val_mae) if clean_val_mae is not None else None
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
            self.stopping_reason = (
                f"Early stopping triggered after {self.patience} epochs without improvement "
                f"beyond min_delta={self.min_delta} (best epoch {self.best_epoch}, "
                f"best score={self.best_score:.6f})."
            )
        return False

    def state_dict(self) -> dict[str, Any]:
        """Serialize controller state for resumable checkpointing."""
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_clean_val_mae": self.best_clean_val_mae,
            "counter": self.counter,
            "should_stop": self.should_stop,
            "stopping_reason": self.stopping_reason,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore controller state from checkpoint."""
        self.patience = int(state["patience"])
        self.min_delta = float(state["min_delta"])
        self.mode = str(state["mode"])
        self.best_score = float(state["best_score"]) if state["best_score"] is not None else None
        self.best_epoch = int(state["best_epoch"]) if state["best_epoch"] is not None else None
        self.best_clean_val_mae = (
            float(state["best_clean_val_mae"])
            if state.get("best_clean_val_mae") is not None
            else None
        )
        self.counter = int(state["counter"])
        self.should_stop = bool(state["should_stop"])
        self.stopping_reason = state.get("stopping_reason")
