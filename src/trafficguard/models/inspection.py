"""Model inspection and analytical parameter-count verification utilities."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from trafficguard.models.base import TrafficForecastModel
from trafficguard.models.cnn import TrafficCNN
from trafficguard.models.cnn_lstm import TrafficCNNLSTM
from trafficguard.models.lstm import TrafficLSTM


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total, trainable, non-trainable parameters and storage bytes."""
    total = 0
    trainable = 0
    param_bytes = 0
    for param in model.parameters():
        n = int(param.numel())
        total += n
        param_bytes += n * int(param.element_size())
        if param.requires_grad:
            trainable += n
    buffer_bytes = sum(int(buf.numel()) * int(buf.element_size()) for buf in model.buffers())
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
        "parameter_storage_bytes": param_bytes,
        "approx_model_memory_bytes": param_bytes + buffer_bytes,
    }


def compute_analytical_parameter_count(model: TrafficForecastModel) -> dict[str, Any]:
    """Independently compute expected layer-by-layer parameter counts from formulas.

    Formulas:
        - Conv1d(in_c, out_c, k, bias=True): out_c * (in_c * k + 1)
        - Linear(in_f, out_f, bias=True): out_f * (in_f + 1)
        - LSTM(in_f, h, num_layers=1, bias=True): 4 * h * (in_f + h + 2)
    """
    breakdown: dict[str, int] = {}
    if isinstance(model, TrafficCNN):
        c1, c2 = model.channels
        k = model.kernel_size
        breakdown["conv1"] = c1 * (model.input_size * k + 1)
        breakdown["conv2"] = c2 * (c1 * k + 1)
        breakdown["fc1"] = model.dense_hidden_size * (model.flattened_dim + 1)
        breakdown["fc_out"] = model.output_size * (model.dense_hidden_size + 1)
    elif isinstance(model, TrafficLSTM):
        h = model.hidden_size
        breakdown["lstm"] = 4 * h * (model.input_size + h + 2)
        breakdown["fc1"] = model.dense_hidden_size * (h + 1)
        breakdown["fc_out"] = model.output_size * (model.dense_hidden_size + 1)
    elif isinstance(model, TrafficCNNLSTM):
        c1 = model.cnn_channels
        k = model.kernel_size
        h = model.lstm_hidden_size
        breakdown["conv1"] = c1 * (model.input_size * k + 1)
        breakdown["lstm"] = 4 * h * (c1 + h + 2)
        breakdown["fc1"] = model.dense_hidden_size * (h + 1)
        breakdown["fc_out"] = model.output_size * (model.dense_hidden_size + 1)
    else:
        raise TypeError(f"Unsupported model class for analytical count: {type(model).__name__}.")

    return {
        "layer_breakdown": breakdown,
        "analytical_total_parameters": int(sum(breakdown.values())),
    }


def _describe_layer(module: nn.Module) -> dict[str, Any]:
    """Extract concise configuration metadata for a PyTorch leaf layer."""
    if isinstance(module, nn.Conv1d):
        return {
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "bias": module.bias is not None,
        }
    if isinstance(module, nn.LSTM):
        return {
            "input_size": module.input_size,
            "hidden_size": module.hidden_size,
            "num_layers": module.num_layers,
            "batch_first": module.batch_first,
            "bidirectional": module.bidirectional,
            "bias": module.bias,
        }
    if isinstance(module, nn.Linear):
        return {
            "in_features": module.in_features,
            "out_features": module.out_features,
            "bias": module.bias is not None,
        }
    if isinstance(module, nn.Flatten):
        return {"start_dim": module.start_dim, "end_dim": module.end_dim}
    return {}


def inspect_model(
    model: TrafficForecastModel,
    batch_size: int = 128,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Inspect layer shapes, parameter counts, and analytical agreement using temporary hooks."""
    target_device = torch.device(device)
    was_training = model.training
    model.to(target_device)
    model.eval()

    layer_records: list[dict[str, Any]] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(name: str, mod: nn.Module):
        def _hook(
            _module: nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> None:
            in_shapes = [list(t.shape) for t in inputs if isinstance(t, torch.Tensor)]
            if isinstance(output, torch.Tensor):
                out_shape: Any = list(output.shape)
            elif (
                isinstance(output, tuple)
                and len(output) > 0
                and isinstance(output[0], torch.Tensor)
            ):
                out_shape = list(output[0].shape)
            else:
                out_shape = None

            mod_params = sum(int(p.numel()) for p in mod.parameters())
            layer_records.append(
                {
                    "name": name,
                    "type": type(mod).__name__,
                    "config": _describe_layer(mod),
                    "input_shapes": in_shapes,
                    "output_shape": out_shape,
                    "parameters": mod_params,
                }
            )

        return _hook

    try:
        for name, mod in model.named_modules():
            if len(list(mod.children())) == 0:
                handles.append(mod.register_forward_hook(_make_hook(name, mod)))

        dummy = torch.zeros(
            (batch_size, model.sequence_length, model.input_size),
            dtype=torch.float32,
            device=target_device,
        )
        with torch.no_grad():
            out = model(dummy)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    param_counts = count_parameters(model)
    analytical = compute_analytical_parameter_count(model)

    return {
        "architecture": model.architecture_id,
        "model_class": type(model).__name__,
        "input_size": model.input_size,
        "sequence_length": model.sequence_length,
        "expected_input_shape": [batch_size, model.sequence_length, model.input_size],
        "output_shape": list(out.shape),
        "architecture_config": model.get_architecture_config(),
        **param_counts,
        "parameter_storage_kb": round(param_counts["parameter_storage_bytes"] / 1024.0, 3),
        "approx_model_memory_kb": round(param_counts["approx_model_memory_bytes"] / 1024.0, 3),
        "analytical_total_parameters": analytical["analytical_total_parameters"],
        "analytical_breakdown": analytical["layer_breakdown"],
        "analytical_matches_actual": (
            analytical["analytical_total_parameters"] == param_counts["trainable_parameters"]
        ),
        "layers": layer_records,
    }
