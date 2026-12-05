# TrafficGuard Neural Architectures & D6 Training Requirements (Phase D5)

Verified on: `2026-12-05`  
Package: `src/trafficguard/models/`  
Artifacts: [model_architecture_summary.json](../results/metrics/model_architecture_summary.json), [model_parameter_counts.csv](../results/metrics/model_parameter_counts.csv), [model_verification.json](../results/metrics/model_verification.json), [model_benchmark.json](../results/metrics/model_benchmark.json), [training_feasibility.json](../results/metrics/training_feasibility.json)

---

## 1. Architecture Summary & Non-Matched Capacity Note

All three models inherit `TrafficForecastModel` ([base.py](../src/trafficguard/models/base.py)), accept `(B, 24, F)` `float32` tensors (`F ∈ {7, 8, 9}`), and return `(B, 1)` standardized next-hour predictions via `build_model(architecture, version, config)` ([factory.py](../src/trafficguard/models/factory.py)).

| Architecture | Class | V1/V2 (`F=7`) | V3 (`F=8`) | V4 (`F=9`) | Storage (V4) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `cnn` | `TrafficCNN` | `56,129` | `56,225` | `56,321` | `220.004 KB` |
| `lstm` | `TrafficLSTM` | `20,801` | `21,057` | `21,313` | `83.254 KB` |
| `cnn_lstm` | `TrafficCNNLSTM` | `27,905` | `28,001` | `28,097` | `109.754 KB` |

> **Comparative Scope Note:** The three architectures intentionally use practical provisional capacities rather than strictly parameter-matched layers. Future accuracy comparisons therefore reflect the chosen architectural configurations, not isolated inductive bias at identical parameter counts.

---

## 2. Measured Engineering Benchmarks (`V4`, `batch_size = 128`, `100` reps)

| Architecture | Device | `B=1` Inf (ms) | `B=128` Inf (ms) | `B=128` Samples/s | Optim Step (ms) | Peak Alloc (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cnn` | `cpu` | `0.317` | `1.205` | `106,250.5` | `5.685` | — |
| `cnn` | `cuda` | `0.797` | `0.789` | `162,189.6` | `4.006` | `19.822` |
| `lstm` | `cpu` | `0.506` | `1.954` | `65,510.0` | `8.278` | — |
| `lstm` | `cuda` | `0.512` | `0.874` | `146,520.1` | `3.324` | `47.192` |
| `cnn_lstm` | `cpu` | `0.663` | `3.363` | `38,056.7` | `13.090` | — |
| `cnn_lstm` | `cuda` | `0.849` | `0.841` | `152,290.3` | `3.642` | `48.478` |

*(For `B=1` single-sample inference, CPU was faster than CUDA across all three V4 models due to GPU kernel-launch overhead, whereas CUDA was `1.4x–3.6x` faster for `B=128` batch inference and training optimizer steps.)*

---

## 3. D6 Training Feasibility & Checkpoint Requirements

- **Planned Grid:** `36` training runs (`3` architectures × `4` versions × `3` seeds `[42, 123, 2026]`), `13,620` samples (`107` batches/epoch at `batch_size=128`), max `30` epochs with early stopping patience `5`.
- **Extrapolated Upper Bound (assuming full 30 epochs without early stopping):** `~40.60` minutes total across all 36 runs on `cuda` (`~13.76` min CNN, `~13.32` min LSTM, `~13.52` min CNN-LSTM), dominated by per-epoch D4 mixed-outage refresh (`~1.66s/epoch` averaged across V1–V4).
- **Recommended D6 Device Policy:** Train on `cuda` (`GeForce GTX 1650`, peak VRAM `< 50 MB` vs `4096 MB` available) with automatic `cpu` fallback; for single-sample (`B=1`) dashboard latency benchmarks, evaluate CPU vs CUDA explicitly.
- **Checkpoint Serialization Contract for D6:** Save PyTorch `state_dict` (never pickle whole model objects), `architecture_config` (`model.get_architecture_config()`), `version`, `seed`, `source_dataset_sha256`, `preprocessing_fingerprint`, `scaler` metadata, and validation loss/epoch metrics; load with `weights_only=True` and `map_location="cpu"` portability.
- **Stricter Determinism Note for D6:** D5 `set_global_seed(seed)` seeds Python, NumPy, PyTorch CPU, and CUDA RNGs without forcing global deterministic cuDNN/CUBLAS flags that may break valid CUDA kernels; if bitwise GPU reproducibility is requested in D6, set `torch.backends.cudnn.deterministic = True`, `cudnn.benchmark = False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` explicitly.
