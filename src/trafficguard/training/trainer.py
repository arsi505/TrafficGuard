"""Production resumable training engine for TrafficGuard neural architectures."""

from __future__ import annotations

import copy
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.evaluation.metrics import MetricAccumulator
from trafficguard.models.base import TrafficForecastModel
from trafficguard.models.factory import build_model
from trafficguard.robustness.reliability_features import get_version_spec
from trafficguard.robustness.robust_dataset import TrafficGuardRobustDataset
from trafficguard.training.checkpointing import (
    atomic_torch_save,
    build_software_metadata,
    capture_rng_states,
    load_verified_checkpoint,
    restore_rng_states,
)
from trafficguard.training.device import resolve_device
from trafficguard.training.early_stopping import EarlyStopping
from trafficguard.training.experiment import (
    RunManifest,
    build_run_identity,
    resolve_checkpoint_dir,
    to_project_relative,
)
from trafficguard.training.history import TrainingHistory
from trafficguard.training.validation import SharedValidationProtocol
from trafficguard.utils.config import load_config, resolve_project_path
from trafficguard.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


def _evaluate_loader_metrics(
    model: TrafficForecastModel,
    loader: DataLoader[Any],
    device: torch.device,
    scaler: TrafficVolumeScaler,
) -> dict[str, Any]:
    """Evaluate model in eval + inference_mode using sample-weighted raw-unit metrics."""
    model.eval()
    acc = MetricAccumulator()
    non_blocking = device.type == "cuda"

    with torch.inference_mode():
        for batch_x, batch_y in loader:
            bx = batch_x.to(device, non_blocking=non_blocking)
            preds_norm_t = model(bx)
            if not torch.isfinite(preds_norm_t).all():
                raise FloatingPointError("Non-finite predictions encountered during validation.")

            preds_norm = preds_norm_t.detach().cpu().numpy().reshape(-1)
            targets_norm = batch_y.detach().cpu().numpy().reshape(-1)
            preds_raw = np.asarray(scaler.inverse_transform(preds_norm), dtype=np.float64)
            targets_raw = np.asarray(scaler.inverse_transform(targets_norm), dtype=np.float64)
            acc.update(
                y_true_norm=targets_norm,
                y_pred_norm=preds_norm,
                y_true_raw=targets_raw,
                y_pred_raw=preds_raw,
            )

    return acc.compute()


def train_single_experiment(
    architecture: str,
    version: str,
    seed: int,
    mode: str = "production",
    config_path: str | Path = "configs/default.yaml",
    config_overrides: dict[str, Any] | None = None,
    train_split: str = "train",
    val_split: str = "validation",
    resume: bool = False,
    restart: bool = False,
    checkpoints_root: str | Path | None = None,
    enable_tensorboard: bool = False,
) -> dict[str, Any]:
    """Train, validate, checkpoint, and manage lifecycle for one (arch, version, seed) run.

    Strictly forbids accessing the 'test' split during training or model selection.
    """
    if train_split != "train":
        raise ValueError(
            f"Training partition must be 'train' (test-data isolation); got {train_split!r}."
        )
    if val_split != "validation":
        raise ValueError(
            f"Validation partition must be 'validation' (test-data isolation); got {val_split!r}."
        )
    if mode not in {"pilot", "production"}:
        raise ValueError(f"Run mode must be 'pilot' or 'production'; got {mode!r}.")
    if resume and restart:
        raise ValueError("Cannot specify both resume=True and restart=True.")

    t_run_start = time.perf_counter()
    base_cfg = load_config(config_path)
    cfg = copy.deepcopy(base_cfg)
    if config_overrides:
        for section, vals in config_overrides.items():
            if isinstance(vals, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(vals)
            else:
                cfg[section] = vals

    arch_key = architecture.strip().lower()
    ver_key = version.strip().upper()
    version_spec = get_version_spec(ver_key)
    seed_int = int(seed)

    train_cfg = cfg["training"]
    batch_size = int(train_cfg["batch_size"])
    max_epochs = int(train_cfg["max_epochs"])
    lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    patience = int(train_cfg["early_stopping_patience"])
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    es_mode = str(train_cfg.get("early_stopping_mode", "min"))
    num_workers = int(train_cfg.get("num_workers", 0))
    train_shuffle = bool(train_cfg.get("train_shuffle", True))
    drop_last = bool(train_cfg.get("drop_last", False))
    device_requested = str(train_cfg.get("device", "auto"))

    device = resolve_device(device_requested)
    ckpt_dir = resolve_checkpoint_dir(
        architecture=arch_key,
        version=ver_key,
        seed=seed_int,
        mode=mode,
        checkpoints_root=checkpoints_root,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = ckpt_dir / "best_model.pt"
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pt"
    manifest_path = ckpt_dir / "run_manifest.json"
    history_csv_path = ckpt_dir / "history.csv"
    history_json_path = ckpt_dir / "history.json"

    # Build shared validation protocol & training dataset (validation split only)
    val_protocol = SharedValidationProtocol.from_config(config_path=config_path)
    processed_dir = resolve_project_path(cfg["paths"]["data_processed"])
    scaler = TrafficVolumeScaler.load(processed_dir / "scaler.json")

    run_ident = build_run_identity(
        architecture=arch_key,
        version=ver_key,
        seed=seed_int,
        mode=mode,
        resolved_config=cfg,
        preprocessing_fingerprint=val_protocol.preprocessing_fingerprint,
        validation_protocol_fingerprint=val_protocol.protocol_fingerprint,
    )

    # Completed-run protection: never silently retrain or overwrite completed runs
    if manifest_path.is_file() and not restart:
        existing = RunManifest.load(manifest_path)
        if existing.status == "completed":
            logger.info(
                "Run %s already completed (best_epoch=%s, best_val_mixed_mae=%.4f); skipping retrain.",
                existing.run_id,
                existing.best_epoch,
                existing.best_val_mixed_mae or 0.0,
            )
            return {
                "skipped_already_completed": True,
                "manifest": existing,
                "history": TrainingHistory.to_dataframe(
                    TrainingHistory(
                        __import__("json").loads(history_json_path.read_text(encoding="utf-8"))
                    )
                )
                if history_json_path.is_file()
                else None,
            }
        if not resume and existing.status in {"running", "interrupted", "failed"}:
            raise FileExistsError(
                f"Incomplete run exists at {ckpt_dir} (status={existing.status!r}). "
                f"Pass resume=True to continue or restart=True to reset."
            )

    if restart:
        for p in (
            best_ckpt_path,
            latest_ckpt_path,
            history_csv_path,
            history_json_path,
            manifest_path,
        ):
            if p.exists():
                p.unlink()

    # Deterministic seeding BEFORE model & DataLoader construction
    set_global_seed(seed_int)
    model = build_model(arch_key, ver_key, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss(reduction="mean")
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta, mode=es_mode)
    history = TrainingHistory()

    dl_generator = torch.Generator(device="cpu")
    dl_generator.manual_seed(seed_int)

    t_ds_start = time.perf_counter()
    train_ds = TrafficGuardRobustDataset.from_config(
        split="train",
        version=ver_key,
        mode="train",
        config_path=config_path,
        experiment_seed=seed_int,
        epoch=0,
    )
    ds_prep_sec = time.perf_counter() - t_ds_start

    val_mixed_loader = val_protocol.create_dataloader(
        version=ver_key,
        regime="mixed",
        batch_size=batch_size,
        device=str(device),
    )
    val_clean_loader = val_protocol.create_dataloader(
        version=ver_key,
        regime="clean",
        batch_size=batch_size,
        device=str(device),
    )

    start_epoch = 0
    prior_runtime = 0.0
    started_at_utc = datetime.now(UTC).isoformat()

    # Interruption recovery from latest_checkpoint.pt
    if resume and latest_ckpt_path.is_file():
        ckpt = load_verified_checkpoint(
            checkpoint_path=latest_ckpt_path,
            expected_architecture=arch_key,
            expected_version=ver_key,
            expected_feature_names=version_spec.feature_names,
            expected_preprocessing_fingerprint=val_protocol.preprocessing_fingerprint,
            expected_validation_fingerprint=val_protocol.protocol_fingerprint,
            expected_seed=seed_int,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        early_stopping.load_state_dict(ckpt["early_stopping_state"])
        history = TrainingHistory(ckpt["history_records"])
        restore_rng_states(ckpt["rng_states"], dataloader_generator=dl_generator)
        start_epoch = int(ckpt["completed_epoch"]) + 1
        prior_runtime = float(ckpt.get("elapsed_runtime_sec", 0.0))
        started_at_utc = str(ckpt.get("started_at_utc", started_at_utc))
        logger.info(
            "Resumed %s from completed epoch %d -> starting at epoch %d.",
            run_ident["run_id"],
            int(ckpt["completed_epoch"]),
            start_epoch,
        )
    elif resume:
        raise FileNotFoundError(f"resume=True requested, but {latest_ckpt_path} does not exist.")

    manifest = RunManifest(
        run_id=run_ident["run_id"],
        mode=mode,
        architecture=arch_key,
        version=ver_key,
        seed=seed_int,
        status="running",
        config_fingerprint=run_ident["config_fingerprint"],
        preprocessing_fingerprint=val_protocol.preprocessing_fingerprint,
        validation_protocol_fingerprint=val_protocol.protocol_fingerprint,
        device_requested=device_requested,
        device_resolved=str(device),
        checkpoint_dir=to_project_relative(ckpt_dir),
        best_checkpoint_path=to_project_relative(best_ckpt_path),
        latest_checkpoint_path=to_project_relative(latest_ckpt_path),
        history_csv_path=to_project_relative(history_csv_path),
        history_json_path=to_project_relative(history_json_path),
        started_at_utc=started_at_utc,
        updated_at_utc=started_at_utc,
        completed_epochs=start_epoch,
    )
    manifest.save(manifest_path)

    tb_writer = None
    if enable_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = (
                resolve_project_path(cfg["paths"]["logs"]) / "tensorboard" / run_ident["run_id"]
            )
            tb_writer = SummaryWriter(log_dir=str(tb_dir))
        except Exception as exc:  # noqa: BLE001
            logger.warning("TensorBoard disabled due to init error: %s", exc)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    non_blocking = device.type == "cuda"
    software_meta = build_software_metadata()

    try:
        for epoch in range(start_epoch, max_epochs):
            if early_stopping.should_stop:
                break

            t_ep_start = time.perf_counter()

            # 1-2. Update training augmentation epoch
            t_aug_start = time.perf_counter()
            train_ds.set_epoch(epoch)
            aug_time = time.perf_counter() - t_aug_start

            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=train_shuffle,
                generator=dl_generator if train_shuffle else None,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=drop_last,
            )

            # 3-13. Train epoch
            model.train()
            train_acc = MetricAccumulator()
            t_comp_start = time.perf_counter()

            for batch_x, batch_y in train_loader:
                bx = batch_x.to(device, non_blocking=non_blocking)
                by = batch_y.to(device, non_blocking=non_blocking)

                optimizer.zero_grad()
                preds = model(bx)
                loss = loss_fn(preds, by)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss {loss.item()} at epoch {epoch}."
                    )

                loss.backward()
                for param in model.parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        raise FloatingPointError(f"Non-finite gradient detected at epoch {epoch}.")
                optimizer.step()

                with torch.no_grad():
                    preds_norm = preds.detach().cpu().numpy().reshape(-1)
                    targets_norm = by.detach().cpu().numpy().reshape(-1)
                    preds_raw = np.asarray(scaler.inverse_transform(preds_norm), dtype=np.float64)
                    targets_raw = np.asarray(
                        scaler.inverse_transform(targets_norm), dtype=np.float64
                    )
                    train_acc.update(
                        y_true_norm=targets_norm,
                        y_pred_norm=preds_norm,
                        y_true_raw=targets_raw,
                        y_pred_raw=preds_raw,
                    )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_compute_time = time.perf_counter() - t_comp_start
            train_metrics = train_acc.compute()

            # 15. Shared fixed validation protocol
            t_val_start = time.perf_counter()
            val_mixed_metrics = _evaluate_loader_metrics(model, val_mixed_loader, device, scaler)
            val_clean_metrics = _evaluate_loader_metrics(model, val_clean_loader, device, scaler)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_time = time.perf_counter() - t_val_start

            # 16. Early stopping & best checkpoint
            is_best = early_stopping.step(
                epoch=epoch,
                monitored_score=val_mixed_metrics["mae"],
                clean_val_mae=val_clean_metrics["mae"],
            )

            epoch_runtime = time.perf_counter() - t_ep_start
            epoch_record = {
                "epoch": epoch,
                "train_normalized_mse": round(train_metrics["normalized_mse"], 6),
                "train_mae": round(train_metrics["mae"], 6),
                "train_rmse": round(train_metrics["rmse"], 6),
                "val_mixed_normalized_mse": round(val_mixed_metrics["normalized_mse"], 6),
                "val_mixed_mae": round(val_mixed_metrics["mae"], 6),
                "val_mixed_rmse": round(val_mixed_metrics["rmse"], 6),
                "val_clean_mae": round(val_clean_metrics["mae"], 6),
                "val_clean_rmse": round(val_clean_metrics["rmse"], 6),
                "learning_rate": lr,
                "epoch_runtime_sec": round(epoch_runtime, 4),
                "augmentation_time_sec": round(aug_time, 4),
                "train_compute_time_sec": round(train_compute_time, 4),
                "validation_time_sec": round(val_time, 4),
                "is_best_checkpoint": bool(is_best),
                "early_stopping_counter": int(early_stopping.counter),
            }
            history.append(epoch_record)
            history.save(ckpt_dir)

            if tb_writer is not None:
                tb_writer.add_scalar("loss/train_norm_mse", train_metrics["normalized_mse"], epoch)
                tb_writer.add_scalar(
                    "loss/val_mixed_norm_mse", val_mixed_metrics["normalized_mse"], epoch
                )
                tb_writer.add_scalar("mae/val_mixed", val_mixed_metrics["mae"], epoch)
                tb_writer.add_scalar("mae/val_clean", val_clean_metrics["mae"], epoch)

            base_ckpt_meta = {
                "architecture_config": model.get_architecture_config(),
                "version": ver_key,
                "feature_names": list(version_spec.feature_names),
                "seed": seed_int,
                "mode": mode,
                "preprocessing_fingerprint": val_protocol.preprocessing_fingerprint,
                "validation_protocol_fingerprint": val_protocol.protocol_fingerprint,
                "resolved_config": cfg,
                "software_metadata": software_meta,
            }

            if is_best:
                atomic_torch_save(
                    {
                        **base_ckpt_meta,
                        "model_state_dict": model.state_dict(),
                        "best_epoch": epoch,
                        "best_val_mixed_mae": float(val_mixed_metrics["mae"]),
                        "best_val_clean_mae": float(val_clean_metrics["mae"]),
                    },
                    best_ckpt_path,
                )

            total_elapsed = prior_runtime + (time.perf_counter() - t_run_start)
            atomic_torch_save(
                {
                    **base_ckpt_meta,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "completed_epoch": epoch,
                    "best_epoch": early_stopping.best_epoch,
                    "best_val_mixed_mae": early_stopping.best_score,
                    "early_stopping_state": early_stopping.state_dict(),
                    "history_records": history.records,
                    "rng_states": capture_rng_states(dl_generator),
                    "elapsed_runtime_sec": total_elapsed,
                    "started_at_utc": started_at_utc,
                },
                latest_ckpt_path,
            )

            manifest.completed_epochs = len(history.records)
            manifest.best_epoch = early_stopping.best_epoch
            manifest.best_val_mixed_mae = early_stopping.best_score
            manifest.best_val_clean_mae = early_stopping.best_clean_val_mae
            manifest.total_runtime_sec = round(total_elapsed, 4)
            manifest.save(manifest_path)

            if early_stopping.should_stop:
                logger.info(
                    "Run %s stopped early: %s", run_ident["run_id"], early_stopping.stopping_reason
                )
                break

        # Restore best checkpoint weights at completion
        if best_ckpt_path.is_file():
            best_payload = load_verified_checkpoint(
                best_ckpt_path,
                expected_architecture=arch_key,
                expected_version=ver_key,
                expected_feature_names=version_spec.feature_names,
                expected_preprocessing_fingerprint=val_protocol.preprocessing_fingerprint,
                expected_validation_fingerprint=val_protocol.protocol_fingerprint,
                expected_seed=seed_int,
            )
            model.load_state_dict(best_payload["model_state_dict"])

        total_elapsed = prior_runtime + (time.perf_counter() - t_run_start)
        manifest.status = "completed"
        manifest.ended_at_utc = datetime.now(UTC).isoformat()
        manifest.total_runtime_sec = round(total_elapsed, 4)
        manifest.early_stopped = bool(early_stopping.should_stop)
        manifest.stopping_reason = (
            early_stopping.stopping_reason
            if early_stopping.should_stop
            else f"Reached max_epochs={max_epochs}."
        )
        if device.type == "cuda":
            manifest.max_cuda_allocated_mb = round(
                torch.cuda.max_memory_allocated(device) / (1024**2), 3
            )
            manifest.max_cuda_reserved_mb = round(
                torch.cuda.max_memory_reserved(device) / (1024**2), 3
            )
        manifest.save(manifest_path)

    except KeyboardInterrupt:
        manifest.status = "interrupted"
        manifest.failure_reason = "Interrupted by KeyboardInterrupt."
        manifest.save(manifest_path)
        raise
    except Exception as exc:
        manifest.status = "failed"
        manifest.failure_reason = f"{type(exc).__name__}: {exc}"
        manifest.save(manifest_path)
        raise
    finally:
        if tb_writer is not None:
            tb_writer.close()

    return {
        "skipped_already_completed": False,
        "dataset_prep_sec": round(ds_prep_sec, 4),
        "manifest": manifest,
        "history": history.to_dataframe(),
        "model": model,
    }
