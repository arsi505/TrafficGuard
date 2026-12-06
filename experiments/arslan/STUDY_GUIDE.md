# Arslan's Study Guide: CNN-LSTM Hybrid Architecture & Forecasting Reliability

**Presentation Pillar:** System Overview, Outage Simulation, `V1–V4` Reliability Pipeline, and `TrafficCNNLSTM` (~14 minutes)  
**Prerequisites:** Read [Shared Fundamentals](../../docs/learning/shared_fundamentals.md) first.

---

## Structured Lecture Sequence (Beginner -> Advanced)

### Lecture 1: Research Motivation & Overall TrafficGuard Architecture
- **Why this matters:** Standard traffic forecasters assume every sensor reading in the past 24 hours is present. In real intelligent transportation systems, loop detectors drop out for hours. Under a 12-hour recent outage (`recent_k12`), `XGBoost Standard V1` degrades from `151.11` MAE to `2051.58` MAE, and `CNN-LSTM V1` degrades from `198.90` to `2036.79` MAE.
- **System Pipeline:**
  1. **Data & Windowing** ([src/trafficguard/data/](../../src/trafficguard/data/)): `48,204` raw rows -> `40,575` cleaned hourly observations -> `38,098` contiguous 24h->1h windows (`22,824` train / `7,541` val / `7,733` test).
  2. **Outage Simulation & Reliability** ([src/trafficguard/robustness/](../../src/trafficguard/robustness/)): Controlled masking + causal imputation + `obs_mask` + `staleness`.
  3. **Unified Model Interface** (`TrafficForecastModel` in [base.py](../../src/trafficguard/models/base.py), instantiated via [factory.py](../../src/trafficguard/models/factory.py)).
  4. **Training & Evaluation** ([src/trafficguard/training/](../../src/trafficguard/training/), [src/trafficguard/evaluation/](../../src/trafficguard/evaluation/)).
  5. **Interactive Dashboard** ([dashboard/app.py](../../dashboard/app.py), 8 Streamlit pages).

### Lecture 2: Dataset Preprocessing & Leakage-Free Splits
- Inspect [preprocessing.py](../../src/trafficguard/data/preprocessing.py), [splitting.py](../../src/trafficguard/data/splitting.py), [scaling.py](../../src/trafficguard/data/scaling.py), and [windowing.py](../../src/trafficguard/data/windowing.py).
- **Key rule:** Chronological split (`60% / 20% / 20%`) before scaling or profile computation; Z-score scaler and `(day_of_week, hour)` median fallback profiles are fit on the training split only.

### Lecture 3: Sensor Outage Patterns, Causal Imputation, Masks & Staleness
- **Outage Patterns** ([patterns.py](../../src/trafficguard/robustness/patterns.py), [scenarios.py](../../src/trafficguard/robustness/scenarios.py)):
  - Primary seen patterns (`k in {3, 6, 9, 12}`): `early` (oldest `k` hours), `middle` (center `k` hours), `recent` (most recent `k` hours before `t+1`).
  - Held-out unseen pattern: `two_burst` (two separated outage bursts).
  - Total evaluation scenarios per model: `1` clean + `12` primary + `4` held-out (`21` scenarios total across `V1–V4`? Note: `1` clean + `12` primary + `4` held-out = `17` base scenarios, plus `4` severity/variant checks = `21` scenarios in [scenario_manifest.json](../../results/metrics/scenario_manifest.json)).
- **Causal Imputation** ([imputation.py](../../src/trafficguard/robustness/imputation.py)):
  - `V1` fills missing standardized traffic with `0.0` (training mean).
  - `V2–V4` use **causal forward-fill** (carrying forward the last observed value strictly at `< t`); if an outage starts at timestep `0` (`early` leading outage), it falls back to the **training-only** `(day_of_week, hour)` median profile—never peeking forward!
- **Observation Mask (`obs_mask`, `V3`):** Binary indicator $m_t \in \{0, 1\}$ (`1` = observed, `0` = imputed) from [reliability_features.py](../../src/trafficguard/robustness/reliability_features.py).
- **Normalized Staleness (`staleness`, `V4`):** Counts consecutive missing hours $s_t$ since the last real observation ($s_t = 0$ if $m_t = 1$, $s_t = s_{t-1} + 1$ if $m_t = 0$), normalized by window length $L = 24$: $\tilde{s}_t = s_t / 24 \in [0, 1]$.

### Lecture 4: `TrafficCNNLSTM` Hybrid Architecture & Tensor Dimensions
- **Source Class:** `TrafficCNNLSTM` in [cnn_lstm.py](../../src/trafficguard/models/cnn_lstm.py).
- **Design Intuition:** A 1D convolution first extracts local short-term temporal motifs (e.g., 3-hour ramp-up/down slopes) across all `F` features, then an LSTM integrates those local motifs across the full 24-hour sequence.
- **Exact Tensor Flow (`forward(self, x)`):**
  1. Input `x`: `(B, 24, F)` where `F in {7, 8, 9}`
  2. `x.transpose(1, 2)`: `(B, F, 24)` (channel-first for `nn.Conv1d`)
  3. `self.conv1` (`Conv1d(F -> 32, kernel_size=3, stride=1, padding=1)`) + `ReLU`: `(B, 32, 24)`
  4. `transpose(1, 2)`: `(B, 24, 32)` (sequence-first for `nn.LSTM`)
  5. `self.lstm` (`nn.LSTM(input_size=32, hidden_size=64, num_layers=1, batch_first=True)`): `(B, 24, 64)`
  6. Last timestep `seq_out[:, -1, :]`: `(B, 64)`
  7. `self.fc1` (`Linear(64 -> 32)`) + `ReLU`: `(B, 32)`
  8. `self.fc_out` (`Linear(32 -> 1)`): `(B, 1)`
- **Exact Trainable Parameters** ([model_parameter_counts.csv](../../results/metrics/model_parameter_counts.csv)):
  - `V1 / V2` (`F=7`): **`27,905`**
  - `V3` (`F=8`): **`28,001`**
  - `V4` (`F=9`): **`28,097`**
  *(Why +96 per extra feature? Only `conv1` input channels increase by 1: `32 filters × 1 channel × kernel_size 3 = 96` weights!)*

### Lecture 5: Hybrid Training, Genuine Results, Ablation & Outage Placement
- **Training Protocol** ([trainer.py](../../src/trafficguard/training/trainer.py)): Adam (`lr=0.001`), MSE loss on standardized target, batch size `64`, max `30` epochs, early stopping (`patience=5`), 3 seeds (`42, 123, 2026`).
- **Genuine CNN-LSTM Findings** ([test_macro_summary.csv](../../results/metrics/test_macro_summary.csv)):
  - `V1` (clean-only): Clean `198.90 ± 56.15`, All-21 **`539.68 ± 43.11`**, Worst `2036.79` (`recent_k12`).
  - `V2` (mixed + causal impute): Clean `209.20 ± 9.30`, All-21 **`237.64 ± 6.86`**.
  - `V3` (`V2 + obs_mask`): Clean `175.22 ± 6.53`, All-21 **`201.80 ± 6.23`**, Held-out `202.96 ± 9.02`.
  - `V4` (`V3 + staleness`): Clean `180.50 ± 11.18`, All-21 **`207.74 ± 11.46`**, Held-out `206.21 ± 12.05`.
- **Ablation & Outage Placement:**
  - `V1 -> V2` and `V2 -> V3` produce massive, consistent gains across all architectures.
  - **Outage Placement:** `recent` outages hurt far more than `early` or `middle` outages because `t+1` depends most strongly on the hours immediately preceding `t+1`.
  - **Honest Conclusion:** `TrafficCNNLSTM` is strong (`201.80` at `V3`), but **`TrafficCNN V3` (`195.48`) is the best overall neural model**, and `V4` staleness slightly hurt `CNN-LSTM` on average (`201.80 -> 207.74`).

### Lecture 6: Dashboard Demonstration Workflow
- Launch via `run_trafficguard.bat` (or `streamlit run dashboard/app.py`).
- Demonstrate [01_research_overview.py](../../dashboard/pages/01_research_overview.py) and [04_robustness_simulator.py](../../dashboard/pages/04_robustness_simulator.py): select a `recent_k12` outage and show `obs_mask` + `staleness` traces alongside `V1` vs `V3`/`V4` predictions.

---

## Important Mathematical Concepts
1. **1D Convolution Output Length:** $L_{\text{out}} = \lfloor (L + 2p - k)/s \rfloor + 1 = \lfloor (24 + 2(1) - 3)/1 \rfloor + 1 = 24$.
2. **Causal Imputation:** $\hat{x}_t = x_{t_{\text{last}}}$ for $t_{\text{last}} = \max\{\tau < t : m_\tau = 1\}$, else training profile $\mu_{\text{dow}(t), \text{hour}(t)}$.
3. **Normalized Staleness:** $\tilde{s}_t = s_t / L$ where $s_t = 0$ if $m_t = 1$ else $s_{t-1} + 1$.

---

## Likely Technical Viva Questions
1. *Why does a `recent` outage degrade forecasting accuracy much more than an `early` outage of the same length `k`?*
2. *How do you guarantee causal imputation does not leak future traffic observations?*
3. *Why did adding 1 input feature (`V2 -> V3` or `V3 -> V4`) add exactly 96 parameters to `TrafficCNNLSTM`?*
4. *Did `CNN-LSTM` beat `CNN` overall? Why or why not?*
5. *What is the difference between `obs_mask` (`V3`) and `staleness` (`V4`), and why did `V4` not universally beat `V3`?*
