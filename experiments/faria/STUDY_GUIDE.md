# Faria's Study Guide: 1D-CNN Architecture & Computational Efficiency

**Presentation Pillar:** 1D Convolution, `TrafficCNN` (`V3` Overall Neural Winner), CPU/CUDA Efficiency & Final Conclusions (~14 minutes)  
**Prerequisites:** Read [Shared Fundamentals](../../docs/learning/shared_fundamentals.md) first.

---

## Structured Lecture Sequence (Beginner -> Advanced)

### Lecture 1: Convolutional Neural Networks & 1D Temporal Convolution
- **Why CNNs for Time Series?** While 2D CNNs scan height × width in images, a **1D-CNN** (`nn.Conv1d`) slides a small filter (kernel) along the **time axis** (`L = 24` hours), learning local temporal patterns such as morning rush-hour slopes, evening drop-offs, or flat imputed segments.
- **Key Mechanics:**
  - **Kernel (`kernel_size = 3`):** Looks at 3 consecutive hours `[t-1, t, t+1]` simultaneously across all `F` input channels.
  - **Stride (`stride = 1`):** Moves 1 hour per step.
  - **Padding (`padding = kernel_size // 2 = 1`):** Adds 1 zero at each end of the 24-hour window so output length stays `L = 24`.
  - **Receptive Field:** Layer 1 sees 3 hours; Layer 2 (`kernel_size = 3` on Layer 1 outputs) sees **5 hours** of original input.
  - **Feature Maps & ReLU:** `conv1` produces `32` feature maps; `conv2` produces `64` feature maps, each passed through `ReLU(z) = max(0, z)`.
  - **Flattening & MLP Head:** Flattens `(B, 64, 24)` into `(B, 1536)` (`64 × 24 = 1536`), then maps `1536 -> 32 -> 1`.

### Lecture 2: `TrafficCNN` Implementation & Exact Parameter Math
- **Source Class:** `TrafficCNN` in [cnn.py](../../src/trafficguard/models/cnn.py), diagram in [01_cnn_architecture_diagram.png](../../results/figures/architectures/01_cnn_architecture_diagram.png).
- **Exact Parameter Calculation** (verified in [model_parameter_counts.csv](../../results/metrics/model_parameter_counts.csv)):
  - `conv1`: `(F × 3 + 1) × 32` -> for `F=8` (`V3`): `(8 × 3 + 1) × 32 = 800`
  - `conv2`: `(32 × 3 + 1) × 64 = 6,208`
  - `fc1`: `1536 × 32 + 32 = 49,184` *(note: most parameters live in `fc1`!)*
  - `fc_out`: `32 × 1 + 1 = 33`
  - **Total `V1`/`V2` (`F=7`):** **`56,129`**
  - **Total `V3` (`F=8`):** **`56,225`** (`+96` = `3 × 32`)
  - **Total `V4` (`F=9`):** **`56,321`** (`+96` = `3 × 32`)

### Lecture 3: `CNN` Training Behavior & Genuine Forecasting Results
- **Training Behavior:** CNN trains without sequential recurrence, converging in ~`20–29` epochs (`~133–197 s` per run across 3 seeds in [model_benchmark.csv](../../results/metrics/model_benchmark.csv)).
- **Genuine CNN Results** ([test_macro_summary.csv](../../results/metrics/test_macro_summary.csv)):
  - `V1`: Clean `256.70 ± 5.53`, Primary Outage `525.34 ± 20.45`, Held-Out `413.66 ± 16.24`, All-21 **`491.28 ± 18.32`**
  - `V2`: Clean `193.51 ± 1.37`, Primary Outage `226.54 ± 4.62`, Held-Out `232.11 ± 4.09`, All-21 **`226.03 ± 3.84`**
  - **`V3` (Best Overall Neural Model):** Clean `168.11 ± 8.02`, Primary Outage **`195.23 ± 5.41`**, Held-Out `203.33 ± 12.66`, All-21 **`195.48 ± 6.75`**
  - `V4`: Clean `179.50 ± 10.12`, Primary Outage `206.52 ± 6.17`, Held-Out `215.54 ± 8.59`, All-21 **`206.95 ± 6.68`**
- **Why `CNN V3` Won Overall:** With `obs_mask` (`V3`), 1D convolutions directly detect outage boundaries and clean segments in parallel across all 24 hours without sequential bottlenecking. Adding `staleness` (`V4`) slightly degraded `CNN` (`195.48 -> 206.95`), showing that raw mask boundaries are cleaner for local convolutions than monotonically increasing staleness counters.

### Lecture 4: Computational Efficiency — CPU vs. CUDA, Latency vs. Throughput
- **Source Data:** [model_benchmark.csv](../../results/metrics/model_benchmark.csv), figures [05_parameter_count_comparison.png](../../results/figures/architectures/05_parameter_count_comparison.png), [06_inference_latency_cpu_vs_cuda.png](../../results/figures/architectures/06_inference_latency_cpu_vs_cuda.png).
- **Key Distinction:**
  - **Latency (single sample, `B=1`):** How fast one forecast returns (milliseconds).
  - **Throughput (batch, `B=256`):** How many forecasts per second (`samples/sec`) the hardware sustains.
- **Verified Benchmarks:**
  - **CPU Single-Sample Latency:** `CNN V3` is the **fastest** at **`0.2976 ms`** (vs `LSTM V4` `0.5062 ms`, `CNN-LSTM V3` `0.6548 ms`) because convolutions parallelize vector instructions while RNNs step sequentially!
  - **CPU Batch Throughput:** `CNN V3` achieves **`111,140.1 samples/s`** (`CNN V1`: `122,982.3 samples/s`), outperforming `LSTM V4` (`65,510.0 samples/s`) and `CNN-LSTM V3` (`48,532.6 samples/s`).
  - **CUDA Batch Throughput:** `CNN V3` reaches **`196,620.6 samples/s`** (`0.651 ms` batch median). Note that for `B=1` single-sample inference, CUDA kernel-launch overhead (`0.6755 ms` for `CNN V3`) is actually *slower* than CPU (`0.2976 ms`)—a classic systems insight!
  - **Parameter Count vs. Speed:** Even though `CNN` has the most parameters (`56,225` vs `21,313` for `LSTM V4`), it is the **fastest** at CPU inference because `Linear`/`Conv1d` operations are parallelizable matrix multiplications, whereas `LSTM` has 24 sequential data-dependent steps.

### Lecture 5: Conventional Baseline Comparison & Overall Conclusions
- **Baselines** ([baselines.py](../../src/trafficguard/evaluation/baselines.py), [F1_baseline_comparison.png](../../results/figures/experiments/F1_baseline_comparison.png)):
  - `Persistence`: `585.01` clean MAE, `1051.45` all-21 MAE.
  - `Seasonal Average`: `284.31` MAE across all scenarios (constant lookup).
  - `XGBoost Standard V1`: **`151.11` clean MAE** (best clean!), but **`520.76` all-21 MAE** (`2051.58` on `recent_k12`).
  - `XGBoost Robust V4`: `168.67 ± 1.87` clean MAE, **`193.96 ± 2.60` held-out MAE** (best held-out!), `199.70 ± 2.05` all-21 MAE.
- **Overall Pareto Takeaway** ([F2_accuracy_efficiency_pareto.png](../../results/figures/experiments/F2_accuracy_efficiency_pareto.png)): `CNN V3` sits on the neural Pareto frontier—achieving the **lowest overall neural MAE (`195.48 ± 6.75`)** and **lowest CPU latency (`0.2976 ms`)**.

### Lecture 6: Dashboard Demonstration Workflow
- Show [07_architecture_explorer.py](../../dashboard/pages/07_architecture_explorer.py) and [06_research_analytics.py](../../dashboard/pages/06_research_analytics.py) to highlight parameter counts, CPU vs. CUDA latency, and the Pareto accuracy–efficiency trade-off.

---

## Likely Technical Viva Questions
1. *Why is `TrafficCNN` faster on CPU (`0.298 ms`) than `TrafficLSTM` (`0.506 ms`) despite having more than 2.6× as many parameters?*
2. *Why is single-sample (`B=1`) inference on GPU slower than on CPU for `TrafficCNN V3`?*
3. *Why do most of `TrafficCNN`'s `56,225` parameters live in `fc1` (`49,184`) rather than the convolutional layers?*
4. *How does `CNN V3` compare against `XGBoost Standard V1` and `XGBoost Robust V4`?*
5. *What happens to `TrafficCNN`'s output length if `padding=0` instead of `padding=kernel_size // 2`?*
