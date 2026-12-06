# TrafficGuard Shared Academic Learning Hub

Welcome to the **TrafficGuard** academic learning hub. This directory provides structured, beginner-friendly technical materials so all three presentation participants—**Arslan**, **Faraz**, and **Faria**—can master both the shared deep learning foundations and their individual presentation specializations using verified source code and genuine experimental results.

> [!NOTE]
> **Development Attribution vs. Presentation Responsibilities:**
> TrafficGuard was developed as one integrated research platform. **Arslan** was responsible for complete technical development across the shared codebase, dataset pipeline, training engine, evaluation suite, and dashboard. The three specialization tracks below represent **academic presentation and conceptual ownership responsibilities**, not separate codebases or fabricated individual development histories.

---

## 1. Project Overview

- **Full Academic Title:** *TrafficGuard: Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow Forecasting Under Temporal Sensor Outages*
- **Core Problem:** Predict next-hour highway traffic volume ($t+1$) from a 24-hour historical window ($t-23 \dots t$) when recent or historical sensor measurements are missing due to temporal outages.
- **Dataset:** Metro Interstate Traffic Volume (UCI ML Repository ID `492`, `CC BY 4.0`, John Hogue, 2019), hourly I-94 westbound volume (`48,204` raw rows -> `40,575` clean hourly steps -> `38,098` contiguous 24h->1h windows split chronologically `60% / 20% / 20%`).
- **Four Progressive Experimental Configurations (`V1`–`V4`):**
  - `V1`: Standard training (clean windows only), 7 base features, zero-filled outages.
  - `V2`: Mixed-outage robustness training (50% clean / 50% simulated outages), 7 base features, causal imputation.
  - `V3`: `V2` + binary observation mask ($m_t \in \{0, 1\}$, 8 features).
  - `V4`: `V3` + normalized staleness ($\tilde{s}_t \in [0, 1]$, 9 features).

---

## 2. Shared Research Objectives

1. Forecast next-hour traffic volume using 24-hour historical windows.
2. Compare **1D-CNN** (`TrafficCNN`), **LSTM** (`TrafficLSTM`), and **CNN-LSTM** (`TrafficCNNLSTM`) under a unified PyTorch interface.
3. Simulate controlled temporal sensor outages (`early`, `middle`, `recent` at `k in {3, 6, 9, 12}` hours, plus held-out `two_burst`).
4. Compare standard (`V1`) vs. mixed-outage (`V2`) vs. mask-aware (`V3`) vs. mask+staleness (`V4`) training.
5. Evaluate generalization to unseen `two_burst` outages and compare against conventional baselines (`persistence`, `seasonal_average`, `xgboost_standard`, `xgboost_robust`).
6. Benchmark forecasting accuracy alongside CPU/CUDA computational efficiency.

---

## 3. Recommended Learning Order

1. **Start Here (Everyone):** Read [Shared Fundamentals](shared_fundamentals.md) to build intuition from basic AI/ML concepts up to sliding windows, standardization, MAE/RMSE, and data-leakage prevention.
2. **Coordinate the Narrative (Everyone):** Read [Presentation Structure](presentation_structure.md) to understand the ~42-minute presentation flow (~14 minutes per presenter), shared knowledge boundaries, and handoffs.
3. **Master Your Track (Individual):**
   - **Arslan (CNN-LSTM & Forecasting Reliability):**
     - [Arslan's Study Guide](../../experiments/arslan/STUDY_GUIDE.md)
     - [Arslan's Study-File Index](../../experiments/arslan/STUDY_FILE_INDEX.md)
     - [Arslan's ChatGPT Study Prompt](../../experiments/arslan/CHATGPT_STUDY_PROMPT.md)
   - **Faraz (LSTM & Held-Out Outage Generalization):**
     - [Faraz's Study Guide](../../experiments/faraz/STUDY_GUIDE.md)
     - [Faraz's Study-File Index](../../experiments/faraz/STUDY_FILE_INDEX.md)
     - [Faraz's ChatGPT Study Prompt](../../experiments/faraz/CHATGPT_STUDY_PROMPT.md)
   - **Faria (1D-CNN & Computational Efficiency):**
     - [Faria's Study Guide](../../experiments/faria/STUDY_GUIDE.md)
     - [Faria's Study-File Index](../../experiments/faria/STUDY_FILE_INDEX.md)
     - [Faria's ChatGPT Study Prompt](../../experiments/faria/CHATGPT_STUDY_PROMPT.md)

---

## 4. Verified Key Research Findings

All numbers below come directly from [test_macro_summary.csv](../../results/metrics/test_macro_summary.csv) and [research_findings.json](../../results/metrics/research_findings.json) across `36` neural runs (`3` architectures × `4` versions × `3` seeds: `42`, `123`, `2026`) and `6` XGBoost runs (`924` total test evaluations):

| Model & Version | Clean MAE (v/h) | Primary Outage MAE (v/h) | Held-Out `two_burst` MAE (v/h) | All-21 Scenarios MAE (v/h) |
| --- | ---: | ---: | ---: | ---: |
| **CNN `V3`** *(Best Overall Neural)* | `168.11 ± 8.02` | `195.23 ± 5.41` | `203.33 ± 12.66` | **`195.48 ± 6.75`** |
| **XGBoost Robust `V4`** | `168.67 ± 1.87` | `203.08 ± 1.95` | **`193.96 ± 2.60`** | `199.70 ± 2.05` |
| **LSTM `V4`** | `174.17 ± 0.94` | `202.43 ± 3.97` | `201.33 ± 4.26` | `200.88 ± 3.79` |
| **CNN-LSTM `V3`** | `175.22 ± 6.53` | `203.17 ± 5.51` | `202.96 ± 9.02` | `201.80 ± 6.23` |
| **XGBoost Standard `V1`** | **`151.11 ± 0.00`** | `596.32 ± 0.00` | `310.94 ± 0.00` | `520.76 ± 0.00` |

**Core Scientific Conclusions:**
1. **Mixed-outage training (`V1 -> V2`)** dramatically reduced outage error across all three neural architectures.
2. **Observation masks (`V2 -> V3`)** improved aggregate accuracy across all three neural architectures.
3. **Staleness (`V3 -> V4`)** is architecture-dependent: it improved **LSTM** (`204.70 -> 200.88` all-21 MAE; `207.68 -> 201.33` held-out MAE) but slightly worsened **CNN** (`195.48 -> 206.95`) and **CNN-LSTM** (`201.80 -> 207.74`).
4. **No single model wins every regime:** `XGBoost Standard V1` wins clean traffic (`151.11` MAE) but collapses on `recent_k12` (`2051.58` MAE); `CNN V3` wins overall (`195.48` MAE) and CPU latency (`0.298 ms`); `XGBoost Robust V4` wins held-out `two_burst` (`193.96` MAE).
