"""Unit tests for TrafficCNN, TrafficLSTM, TrafficCNNLSTM, inspection, and seeding."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from trafficguard.models import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_VERSIONS,
    TrafficCNN,
    TrafficCNNLSTM,
    TrafficLSTM,
    build_model,
    build_model_from_metadata,
    compute_analytical_parameter_count,
    count_parameters,
    inspect_model,
)
from trafficguard.utils.reproducibility import set_global_seed

EXPECTED_PARAM_COUNTS: dict[tuple[str, str], int] = {
    ("cnn", "v1"): 56129,
    ("cnn", "v2"): 56129,
    ("cnn", "v3"): 56225,
    ("cnn", "v4"): 56321,
    ("lstm", "v1"): 20801,
    ("lstm", "v2"): 20801,
    ("lstm", "v3"): 21057,
    ("lstm", "v4"): 21313,
    ("cnn_lstm", "v1"): 27905,
    ("cnn_lstm", "v2"): 27905,
    ("cnn_lstm", "v3"): 28001,
    ("cnn_lstm", "v4"): 28097,
}


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
@pytest.mark.parametrize("ver", SUPPORTED_VERSIONS)
def test_all_12_combinations_parameter_counts_and_shapes(arch: str, ver: str) -> None:
    """Verify exact analytical and actual parameter counts and (B, 24, F) -> (B, 1) shapes."""
    model = build_model(arch, ver)
    actual = count_parameters(model)["trainable_parameters"]
    analytical = compute_analytical_parameter_count(model)["analytical_total_parameters"]
    assert actual == analytical
    assert actual == EXPECTED_PARAM_COUNTS[(arch, ver)]

    info = inspect_model(model, batch_size=16, device="cpu")
    assert info["analytical_matches_actual"] is True
    assert info["output_shape"] == [16, 1]
    # Verify temporary forward hooks were cleanly removed
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
@pytest.mark.parametrize("batch_size", [1, 16, 128])
def test_forward_batch_sizes_and_input_non_mutation(arch: str, batch_size: int) -> None:
    """SYNTHETIC FIXTURE: Verify B=1, 16, 128 forward outputs and input tensor immutability."""
    model = build_model(arch, "v4")
    model.eval()
    x = torch.randn((batch_size, 24, 9), dtype=torch.float32)
    x_before = x.clone()
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (batch_size, 1)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert torch.equal(x, x_before)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_input_validation_errors(arch: str) -> None:
    """Verify invalid tensor ranks, feature counts, sequence lengths, and dtypes raise errors."""
    model = build_model(arch, "v1")  # expects (B, 24, 7)

    with pytest.raises(TypeError):
        model([[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3D input tensor"):
        model(torch.randn(24, 7, dtype=torch.float32))
    with pytest.raises(ValueError, match="sequence_length"):
        model(torch.randn(4, 12, 7, dtype=torch.float32))
    with pytest.raises(ValueError, match="input_size"):
        model(torch.randn(4, 24, 9, dtype=torch.float32))
    with pytest.raises(TypeError, match="float32"):
        model(torch.randn(4, 24, 7, dtype=torch.float64))


def test_architecture_constructor_validation() -> None:
    """Verify kernel size, channel count, and unidirectional constraints are enforced."""
    with pytest.raises(ValueError, match="odd"):
        TrafficCNN(input_size=7, kernel_size=4)
    with pytest.raises(ValueError, match="2 positive"):
        TrafficCNN(input_size=7, channels=(32,))
    with pytest.raises(ValueError, match="unidirectional"):
        TrafficLSTM(input_size=7, bidirectional=True)
    with pytest.raises(ValueError, match="odd"):
        TrafficCNNLSTM(input_size=7, kernel_size=2)
    with pytest.raises(ValueError, match="unidirectional"):
        TrafficCNNLSTM(input_size=7, bidirectional=True)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_deterministic_initialization_and_serialization_roundtrip(arch: str, tmp_path) -> None:
    """Verify seed reproducibility and state_dict + metadata reload equivalence."""
    set_global_seed(42)
    m1 = build_model(arch, "v4")
    set_global_seed(42)
    m2 = build_model(arch, "v4")
    set_global_seed(123)
    m3 = build_model(arch, "v4")

    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)
    assert any(
        not torch.equal(p1, p3) for p1, p3 in zip(m1.parameters(), m3.parameters(), strict=True)
    )

    m1.eval()
    x_probe = torch.randn(4, 24, 9, dtype=torch.float32)
    with torch.inference_mode():
        y_expected = m1(x_probe)

    ckpt_path = tmp_path / f"{arch}.pt"
    torch.save(
        {
            "state_dict": m1.state_dict(),
            "architecture_config": m1.get_architecture_config(),
        },
        ckpt_path,
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    rebuilt = build_model_from_metadata(payload["architecture_config"])
    rebuilt.load_state_dict(payload["state_dict"])
    rebuilt.eval()
    with torch.inference_mode():
        y_reloaded = rebuilt(x_probe)
    assert torch.allclose(y_expected, y_reloaded, atol=1e-6)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_synthetic_backward_and_bounded_learning_sanity(arch: str) -> None:
    """SYNTHETIC FIXTURE: Verify finite gradients, Adam updates, and bounded loss drop."""
    set_global_seed(2026)
    x_syn = torch.randn(32, 24, 9, dtype=torch.float32)
    y_syn = (0.6 * x_syn[:, -1, 0] + 0.3 * x_syn[:, -2, 0]).unsqueeze(1)

    set_global_seed(42)
    model = build_model(arch, "v4")
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = nn.MSELoss()

    before = [p.detach().clone() for p in model.parameters()]
    losses: list[float] = []
    for _ in range(25):
        opt.zero_grad()
        loss = loss_fn(model(x_syn), y_syn)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        opt.step()
        losses.append(float(loss.detach().item()))

    assert any(
        not torch.equal(b, c.detach()) for b, c in zip(before, model.parameters(), strict=True)
    )
    assert losses[-1] < losses[0] * 0.5


@pytest.mark.gpu
@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_cuda_forward_and_backward_execution(arch: str) -> None:
    """SYNTHETIC FIXTURE: Verify CUDA forward and backward execution when GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this environment.")

    dev = torch.device("cuda:0")
    model = build_model(arch, "v4").to(dev)
    x = torch.randn(8, 24, 9, dtype=torch.float32, device=dev)
    y = torch.randn(8, 1, dtype=torch.float32, device=dev)

    out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (8, 1)
    assert torch.isfinite(out).all()

    loss = nn.MSELoss()(out, y)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert p.grad.device.type == "cuda"
        assert torch.isfinite(p.grad).all()
