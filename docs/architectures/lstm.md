# TrafficLSTM Architecture Specification (Faraz)

Implementation: [src/trafficguard/models/lstm.py](../../src/trafficguard/models/lstm.py)  
Diagrams: [02_lstm_architecture_diagram.png](../../results/figures/architectures/02_lstm_architecture_diagram.png), [04_lstm_cell_conceptual_diagram.png](../../results/figures/architectures/04_lstm_cell_conceptual_diagram.png)

---

## 1. Purpose & Role in TrafficGuard

`TrafficLSTM` is a compact single-layer unidirectional Long Short-Term Memory network representing sequential recurrent modeling in TrafficGuard, with particular relevance for evaluating unseen outage generalization (`two_burst`).

---

## 2. Layer-by-Layer Architecture & Verified Shapes

Default configuration (`sequence_length = 24`, `hidden_size = 64`, `num_layers = 1`, `bidirectional = False`, `dense_hidden_size = 32`, `output_size = 1`):

| Stage | Operation | Input Shape | Output Shape |
| :--- | :--- | :--- | :--- |
| Input | Historical window | `(B, 24, F)` | `(B, 24, F)` |
| Recurrent Layer | `nn.LSTM(F, 64, num_layers=1, batch_first=True)` | `(B, 24, F)` | `out: (B, 24, 64)`, `h_n/c_n: (1, B, 64)` |
| Sequence Summary | Final timestep `out[:, -1, :]` | `(B, 24, 64)` | `(B, 64)` |
| Dense Hidden | `Linear(64, 32) + ReLU` | `(B, 64)` | `(B, 32)` |
| Output | `Linear(32, 1)` (unbounded regression) | `(B, 32)` | `(B, 1)` |

Each independent batch begins with PyTorch's default zero initial hidden/cell states; recurrent states are never carried across unrelated forecasting windows.

---

## 3. Fundamental Equations & Memory Mechanism

At each historical timestep $t \in \{0, \dots, 23\}$ with input $x_t \in \mathbb{R}^F$ and previous hidden/cell states $(h_{t-1}, C_{t-1})$:
$$
\begin{aligned}
i_t &= \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{t-1} + b_{hi}) && \text{(input gate)} \\
f_t &= \sigma(W_{if} x_t + b_{if} + W_{hf} h_{t-1} + b_{hf}) && \text{(forget gate)} \\
g_t &= \tanh(W_{ig} x_t + b_{ig} + W_{hg} h_{t-1} + b_{hg}) && \text{(candidate cell state)} \\
o_t &= \sigma(W_{io} x_t + b_{io} + W_{ho} h_{t-1} + b_{ho}) && \text{(output gate)} \\
C_t &= f_t \odot C_{t-1} + i_t \odot g_t && \text{(cell state update)} \\
h_t &= o_t \odot \tanh(C_t) && \text{(hidden state output)}
\end{aligned}
$$
Production execution uses PyTorch's fused `torch.nn.LSTM` implementation (cuDNN/ATen) with both `bias_ih` and `bias_hh` vectors rather than a manual Python cell loop.

---

## 4. Analytical & Actual Trainable Parameters

Using `LSTM: 4 * h * (in + h + 2)` and `Linear: out * (in + 1)`:

| Variant | $F$ | `lstm` | `fc1` | `fc_out` | Total (Analytical = PyTorch) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **V1 / V2** | `7` | `18,688` | `2,080` | `33` | **`20,801`** |
| **V3** | `8` | `18,944` | `2,080` | `33` | **`21,057`** |
| **V4** | `9` | `19,200` | `2,080` | `33` | **`21,313`** |

---

## 5. Forward Propagation, Backpropagation & Key Functions

- **Forward:** `TrafficLSTM.forward(x)` validates `(B, 24, F)` `float32` tensors, computes the 24-step recurrent sequence, extracts `seq_out[:, -1, :]` (equivalent to `h_n[-1]`), and applies `fc1 -> ReLU -> fc_out`.
- **Backpropagation:** Truncated to the 24-step window via Backpropagation Through Time (BPTT) inside `nn.LSTM`, updating gate matrices and MLP head parameters via `Adam`.
- **Key Interfaces:** `TrafficLSTM` ([lstm.py](../../src/trafficguard/models/lstm.py)), `build_model("lstm", version)` ([factory.py](../../src/trafficguard/models/factory.py)).

---

## 6. Advantages, Limitations & Verified Measurements

- **Advantages:** Smallest parameter count (`21,313` for V4); strictly sequential gating over time; fastest optimizer step on CUDA (`3.324 ms` at `B=128` for V4) and fastest single-sample CUDA inference (`0.512 ms`).
- **Limitations:** Sequential recurrence limits intra-sequence parallelism on CPU (`8.278 ms` optimizer step); single-step final hidden bottleneck (`64` dims) must retain early-window context across 24 hours.
- **Verified Engineering Benchmarks (`V4`, `B=128`, `100` reps):**
  - CPU: `B=1` `0.506 ms`, `B=128` `1.954 ms`, optimizer step `8.278 ms`.
  - CUDA (`GTX 1650`): `B=1` `0.512 ms`, `B=128` `0.874 ms` (`146,520.1` samples/s), optimizer step `3.324 ms`, peak allocated `47.192 MB`.
- **Tests:** [tests/unit/test_models.py](../../tests/unit/test_models.py), [tests/unit/test_model_factory.py](../../tests/unit/test_model_factory.py), [tests/integration/test_model_pipeline.py](../../tests/integration/test_model_pipeline.py).
