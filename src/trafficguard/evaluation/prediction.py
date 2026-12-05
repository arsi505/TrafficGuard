"""Model inference helper returning both normalized and raw vehicles/hour predictions."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from trafficguard.data.scaling import TrafficVolumeScaler
from trafficguard.models.base import TrafficForecastModel


def predict_pytorch_model(
    model: TrafficForecastModel,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    scaler: TrafficVolumeScaler,
) -> dict[str, np.ndarray]:
    """Run inference in eval/inference_mode and inverse-transform predictions to vehicles/hour."""
    model.eval()
    preds_norm_chunks: list[np.ndarray] = []
    targets_norm_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_x, batch_y in dataloader:
            bx = batch_x.to(device, non_blocking=(device.type == "cuda"))
            out = model(bx)
            if not torch.isfinite(out).all():
                raise ValueError("Model inference produced non-finite predictions.")
            preds_norm_chunks.append(out.detach().cpu().numpy().reshape(-1))
            targets_norm_chunks.append(batch_y.detach().cpu().numpy().reshape(-1))

    preds_norm = np.concatenate(preds_norm_chunks).astype(np.float64)
    targets_norm = np.concatenate(targets_norm_chunks).astype(np.float64)
    preds_raw = np.asarray(scaler.inverse_transform(preds_norm), dtype=np.float64)
    targets_raw = np.asarray(scaler.inverse_transform(targets_norm), dtype=np.float64)

    return {
        "y_pred_norm": preds_norm,
        "y_true_norm": targets_norm,
        "y_pred_raw": preds_raw,
        "y_true_raw": targets_raw,
    }
