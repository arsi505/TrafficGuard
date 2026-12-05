# Arslan — Research Component Evidence Package

**Component Scope:** Hybrid CNN-LSTM Architecture, Controlled Sensor Outage Simulation & Causal Reliability Pipeline, Robustness Evaluation (`V1–V4`), and Complete System Integration.  
*(Note: Per project integrity policy, Arslan also executed the unified software engineering across all D1–D7 phases using one shared codebase and dataset pipeline.)*

---

## 1. Key Quantitative Evidence (`CNN-LSTM` Family & Robustness Pipeline)

All metrics below are directly measured on the frozen `7,662`-sample test split (`results/metrics/baseline_comparison.csv`, `ablation_results.csv`, `trained_model_benchmark.csv`) across `3` seeds `[42, 123, 2026]`:

| Version | Clean MAE | Primary Outages (16) MAE | Held-Out Two-Burst (4) MAE | Worst-Case (`recent_k12`/`k6`) MAE | All 21 Scenarios MAE | Parameters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNN-LSTM V1` | `198.90 ± 56.15` | `602.04 ± 65.06` | `375.44 ± 22.39` | `2036.79 ± 362.35` | `539.68 ± 43.11` | `27,905` |
| `CNN-LSTM V2` | `209.20 ± 9.30` | `239.56 ± 6.17` | `237.06 ± 9.08` | `317.95 ± 7.50` | `237.64 ± 6.86` | `27,905` |
| **`CNN-LSTM V3`** | **`175.22 ± 6.53`** | **`203.17 ± 5.51`** | **`202.96 ± 9.02`** | **`266.09 ± 6.88`** | **`201.80 ± 6.23`** | `28,001` |
| `CNN-LSTM V4` | `180.50 ± 11.18` | `209.82 ± 11.35` | `206.21 ± 12.05` | `271.82 ± 19.89` | `207.74 ± 11.46` | `28,097` |

### Paired Seed-Matched Ablation Highlights (`CNN-LSTM`)
- **Mixed-outage training (`V1 -> V2`):** `-362.48` MAE (`-59.80%`, `3/3` seeds) on primary outages; `-1,732.83` (`-84.67%`, `3/3` seeds) on `recent_k12`.
- **Observation mask (`V2 -> V3`):** `-36.39` MAE (`-15.14%`, `3/3` seeds) on primary outages; `-34.10` MAE (`-14.28%`, `3/3` seeds) on held-out `two_burst`.
- **Staleness channel (`V3 -> V4`):** Slight regression on `CNN-LSTM` (`+6.65` primary outage MAE, `0/3` seeds) relative to mask-only `V3`, while still improving massively over `V1` (`-392.22` primary outage MAE, `-64.89%`, `3/3` seeds).
- **Comparative Position:** Across all 36 neural runs, `1D-CNN V3` (`195.48`) and `LSTM V4` (`200.88`) lead `CNN-LSTM V3` (`201.80`) and `CNN-LSTM V4` (`207.74`) on 21-scenario MAE, demonstrating that pure convolutional (`V3`) or recurrent (`V4`) encoders capture 24h outage patterns at least as effectively as the compact `28k`-parameter hybrid under fixed `lr=0.001, max_epochs=30` settings.

---

## 2. Core Modules & Verification Artifacts

- **Robustness Simulation (`src/trafficguard/robustness/`):** `patterns.py`, `imputation.py`, `reliability_features.py`, `scenarios.py`, `simulator.py`, `robust_dataset.py`.
- **Hybrid Model (`src/trafficguard/models/cnn_lstm.py`):** 27,905–28,097 parameters, `1.064 ms` pure CUDA batch-128 latency (`1.548 ms` end-to-end).
- **Primary Result Files:** `results/metrics/baseline_comparison.csv`, `results/metrics/ablation_results.csv`, `results/metrics/robustness_degradation.csv`, `results/metrics/outage_position_analysis.csv`, `results/metrics/research_findings.json`.
- **Relevant Figures:** `B1`, `B2`, `C1`, `C2`, `D1`, `G1`, `H1` under `results/figures/experiments/`.
