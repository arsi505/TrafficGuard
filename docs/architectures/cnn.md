# TrafficCNN Architecture Specification (Faria)

Implementation: [src/trafficguard/models/cnn.py](../../src/trafficguard/models/cnn.py)  
Diagram: [results/figures/architectures/01_cnn_architecture_diagram.png](../../results/figures/architectures/01_cnn_architecture_diagram.png)

---

## 1. Purpose & Role in TrafficGuard

`TrafficCNN` is a compact two-layer 1D convolutional neural network designed to evaluate local temporal pattern extraction and computational efficiency across clean (`V1`), mixed-outage (`V2`), mask-aware (`V3`), and mask+staleness-aware (`V4`) traffic forecasting experiments.

---

## 2. Layer-by-Layer Architecture & Verified Shapes

Default configuration (`sequence_length = 24`, `channels = [32, 64]`, `kernel_size = 3`, `stride = 1`, `padding = 1`, `dense_hidden_size = 32`, `output_size = 1`):

| Stage | Operation | Input Shape | Output Shape |
| :--- | :--- | :--- | :--- |
| Input | Historical window | `(B, 24, F)` | `(B, 24, F)` |
| Transpose | Channel-first conversion (`transpose(1, 2)`) | `(B, 24, F)` | `(B, F, 24)` |
| Conv Block 1 | `Conv1d(F, 32, k=3, s=1, p=1) + ReLU` | `(B, F, 24)` | `(B, 32, 24)` |
| Conv Block 2 | `Conv1d(32, 64, k=3, s=1, p=1) + ReLU` | `(B, 32, 24)` | `(B, 64, 24)` |
| Flatten | `Flatten(start_dim=1)` | `(B, 64, 24)` | `(B, 1536)` |
| Dense Hidden | `Linear(1536, 32) + ReLU` | `(B, 1536)` | `(B, 32)` |
| Output | `Linear(32, 1)` (unbounded regression) | `(B, 32)` | `(B, 1)` |

---

## 3. Fundamental Equations & Receptive Field

For each output channel $c_{\text{out}}$ at historical timestep $t \in \{0, \dots, 23\}$:
$$
y_{c_{\text{out}}, t} = \text{ReLU}\!\left(b_{c_{\text{out}}} + \sum_{c_{\text{in}}=1}^{C_{\text{in}}} \sum_{m=-1}^{1} W_{c_{\text{out}}, c_{\text{in}}, m} \, x_{c_{\text{in}}, t+m}\right)
$$
- **Receptive Field:** Two stacked `kernel_size = 3, stride = 1, dilation = 1` layers give each second-layer feature a `5`-hour receptive field ($1 + (3-1) + (3-1) = 5$) within the historical window.
- **Global Window Aggregation:** Flattening `(B, 64, 24) -> (B, 1536)` allows `fc1` to combine local convolutional motifs across all 24 historical positions before projecting to the scalar forecast.
- **Window Causality Clarification:** Both convolutions use symmetric `padding = 1` within the fully observed/imputed 24-hour historical input `[t-24 .. t-1]`. Thus, internal filters inspect neighboring historical steps on both sides inside the window, while never accessing the target at $t$ or any post-window observations. These are **not** strictly causal streaming convolutions.

---

## 4. Analytical & Actual Trainable Parameters

Using `Conv1d: out*(in*k + 1)` and `Linear: out*(in + 1)`:

| Variant | $F$ | `conv1` | `conv2` | `fc1` | `fc_out` | Total (Analytical = PyTorch) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **V1 / V2** | `7` | `704` | `6,208` | `49,184` | `33` | **`56,129`** |
| **V3** | `8` | `800` | `6,208` | `49,184` | `33` | **`56,225`** |
| **V4** | `9` | `896` | `6,208` | `49,184` | `33` | **`56,321`** |

---

## 5. Forward Propagation, Backpropagation & Key Functions

- **Forward:** `TrafficCNN.forward(x)` validates `(B, 24, F)` `float32` tensors via `validate_input`, transposes to `(B, F, 24)`, applies two Conv+ReLU blocks, flattens dynamically to `c2 * conv_output_length`, and maps through `fc1 -> ReLU -> fc_out`.
- **Backpropagation:** Gradients flow from MSE loss through `fc_out`, `fc1`, across all `24` temporal positions of `conv2` and `conv1`, updating weights via `Adam`.
- **Key Interfaces:** `TrafficCNN` ([cnn.py](../../src/trafficguard/models/cnn.py)), `build_model("cnn", version)` ([factory.py](../../src/trafficguard/models/factory.py)), `inspect_model` ([inspection.py](../../src/trafficguard/models/inspection.py)).

---

## 6. Advantages, Limitations & Verified Measurements

- **Advantages:** Parallelizable 1D convolutions across all 24 timesteps; fastest batch inference (`0.789 ms` on CUDA and `1.205 ms` on CPU at `B=128` for V4) and fastest `B=1` CPU inference (`0.317 ms`).
- **Limitations:** Highest parameter count among the three models (`56,321` for V4, dominated by the flattened `1536 -> 32` projection); fixed `sequence_length` due to flattening; relies on D4 causal imputation rather than native recurrence.
- **Verified Engineering Benchmarks (`V4`, `B=128`, `100` reps):**
  - CPU: `B=1` `0.317 ms`, `B=128` `1.205 ms`, optimizer step `5.685 ms`.
  - CUDA (`GTX 1650`): `B=1` `0.797 ms`, `B=128` `0.789 ms` (`162,189.6` samples/s), optimizer step `4.006 ms`, peak allocated `19.822 MB`.
- **Tests:** [tests/unit/test_models.py](../../tests/unit/test_models.py), [tests/unit/test_model_factory.py](../../tests/unit/test_model_factory.py), [tests/integration/test_model_pipeline.py](../../tests/integration/test_model_pipeline.py).
