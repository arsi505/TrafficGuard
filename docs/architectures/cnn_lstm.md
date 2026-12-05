# TrafficCNNLSTM Hybrid Architecture Specification (Arslan)

Implementation: [src/trafficguard/models/cnn_lstm.py](../../src/trafficguard/models/cnn_lstm.py)  
Diagram: [03_cnn_lstm_architecture_diagram.png](../../results/figures/architectures/03_cnn_lstm_architecture_diagram.png)

---

## 1. Purpose & Role in TrafficGuard

`TrafficCNNLSTM` combines local temporal feature extraction via 1D convolution with sequential memory modeling via a unidirectional LSTM, serving as the hybrid architecture alongside controlled outage simulation and robustness evaluation.

---

## 2. Layer-by-Layer Architecture & Verified Shapes

Default configuration (`sequence_length = 24`, `cnn_channels = 32`, `kernel_size = 3`, `stride = 1`, `padding = 1`, `lstm_hidden_size = 64`, `lstm_num_layers = 1`, `bidirectional = False`, `dense_hidden_size = 32`, `output_size = 1`):

| Stage | Operation | Input Shape | Output Shape |
| :--- | :--- | :--- | :--- |
| Input | Historical window | `(B, 24, F)` | `(B, 24, F)` |
| Transpose 1 | Channel-first conversion | `(B, 24, F)` | `(B, F, 24)` |
| Temporal Conv | `Conv1d(F, 32, k=3, s=1, p=1) + ReLU` | `(B, F, 24)` | `(B, 32, 24)` |
| Transpose 2 | Restore temporal sequence order | `(B, 32, 24)` | `(B, 24, 32)` |
| Recurrent Layer | `nn.LSTM(32, 64, num_layers=1, batch_first=True)` | `(B, 24, 32)` | `(B, 24, 64)` |
| Sequence Summary | Final timestep `out[:, -1, :]` | `(B, 24, 64)` | `(B, 64)` |
| Dense Hidden | `Linear(64, 32) + ReLU` | `(B, 64)` | `(B, 32)` |
| Output | `Linear(32, 1)` (unbounded regression) | `(B, 32)` | `(B, 1)` |

---

## 3. Temporal Preservation & Causality Clarification

Unlike `TrafficCNN`, `TrafficCNNLSTM` does **not** flatten after convolution. Instead, `conv1` transforms each hourly vector from $F$ raw/reliability channels into $32$ local motif channels while preserving all `24` sequential positions (`(B, 32, 24) -> (B, 24, 32)`), which the LSTM then integrates sequentially across time.

- **Window Causality Clarification:** Because `conv1` uses symmetric `padding = 1` over the complete `[t-24 .. t-1]` historical window, each step in `(B, 24, 32)` reflects a 3-hour local historical neighborhood (`t-1, t, t+1` within the past window), while never accessing the target at $t$ or post-window observations.

---

## 4. Analytical & Actual Trainable Parameters

Using `Conv1d: 32*(F*3 + 1)`, `LSTM: 4*64*(32 + 64 + 2)`, and `Linear`:

| Variant | $F$ | `conv1` | `lstm` | `fc1` | `fc_out` | Total (Analytical = PyTorch) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **V1 / V2** | `7` | `704` | `25,088` | `2,080` | `33` | **`27,905`** |
| **V3** | `8` | `800` | `25,088` | `2,080` | `33` | **`28,001`** |
| **V4** | `9` | `896` | `25,088` | `2,080` | `33` | **`28,097`** |

---

## 5. Forward Propagation, Backpropagation & Key Functions

- **Forward:** `TrafficCNNLSTM.forward(x)` validates `(B, 24, F)` `float32` tensors, transposes to `(B, F, 24)`, applies `conv1 + ReLU`, transposes back to `(B, 24, 32)`, runs `nn.LSTM`, extracts `seq_out[:, -1, :]`, and maps through `fc1 -> ReLU -> fc_out`.
- **Backpropagation:** Gradients propagate from MSE loss through `fc_out` and `fc1`, across 24 BPTT steps in `lstm`, and into `conv1` filters across all 24 positions.
- **Key Interfaces:** `TrafficCNNLSTM` ([cnn_lstm.py](../../src/trafficguard/models/cnn_lstm.py)), `build_model("cnn_lstm", version)` ([factory.py](../../src/trafficguard/models/factory.py)).

---

## 6. Advantages, Limitations & Verified Measurements

- **Advantages:** Combines local multi-channel convolutional feature extraction (e.g., joint traffic-mask-staleness transitions) with sequential recurrent aggregation at roughly half the parameters of `TrafficCNN` (`28,097` vs. `56,321` for V4).
- **Limitations:** Sequential LSTM stage makes CPU inference (`3.363 ms` at `B=128`) and CPU optimizer steps (`13.090 ms`) slower than pure `TrafficCNN`, though CUDA execution runs in `0.841 ms` (`B=128` inference) and `3.642 ms` (optimizer step).
- **Verified Engineering Benchmarks (`V4`, `B=128`, `100` reps):**
  - CPU: `B=1` `0.663 ms`, `B=128` `3.363 ms`, optimizer step `13.090 ms`.
  - CUDA (`GTX 1650`): `B=1` `0.849 ms`, `B=128` `0.841 ms` (`152,290.3` samples/s), optimizer step `3.642 ms`, peak allocated `48.478 MB`.
- **Tests:** [tests/unit/test_models.py](../../tests/unit/test_models.py), [tests/unit/test_model_factory.py](../../tests/unit/test_model_factory.py), [tests/integration/test_model_pipeline.py](../../tests/integration/test_model_pipeline.py).
