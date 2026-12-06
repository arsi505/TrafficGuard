# TrafficGuard — Final Project Summary

**Academic Title:** *TrafficGuard: Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow Forecasting Under Temporal Sensor Outages*  
**Release Version:** `v1.0.0` (Local Release Ready)

---

## 1. Research Motivation & Implemented System
Roadside loop detectors frequently experience missing observations. TrafficGuard provides one integrated PyTorch + Streamlit research system implementing leakage-safe chronological preprocessing (`D3`), deterministic controlled sensor outage simulation with causal forward-fill and training-only fallback (`D4`), three neural architectures (`TrafficCNN`, `TrafficLSTM`, `TrafficCNNLSTM`, `D5`), resumable training and conventional baselines (`D6`), full 924-evaluation scientific testing (`D7`), an 8-page interactive Streamlit application (`D8`), independent QA (`D9`), and reproducible release packaging (`D10`).

---

## 2. Core Verified Findings
- **Overall 21-Scenario Performance:** **`1D-CNN V3`** (also the pre-test validation winner) achieved the lowest overall test MAE (`195.48 ± 6.75` vehicles/hour), outperforming `XGBoost-Robust V4` (`199.70 ± 2.05`), `LSTM V4` (`200.88 ± 3.79`), and `CNN-LSTM V3` (`201.80 ± 6.23`).
- **Clean vs. Outage Sensitivity:** `XGBoost-Standard V1` achieved the lowest clean MAE (`151.11 ± 0.00`) but degraded to `596.32` on primary outages (`2,051.58` on `recent_k12`).
- **Held-Out Generalization (`two_burst`):** `XGBoost-Robust V4` led overall (`193.96 ± 2.60`), while `LSTM V4` led all neural architectures (`201.33 ± 4.26`).
- **Ablation Insights (`V1→V2→V3→V4`):** Mixed-outage training (`V2`) and explicit observation masks (`V3`) improved all three neural architectures across all 3 seeds (`-57.8%` to `-62.8%` total `V1→V4` MAE reduction). Staleness (`V4`) improved `LSTM` (`-3.23` MAE on primary outages, `-6.35` on held-out) while slightly degrading `1D-CNN` (`+11.29`) and `CNN-LSTM` (`+6.65`) relative to `V3`.

---

## 3. Independent Verification & Limitations
- Verified via `128` automated `pytest` tests, `19/19` scientific integrity checks, `924/924` zero-discrepancy independent metric recalculations, `876/876` archived prediction equivalence checks (`max_abs_discrepancy = 0.000977` v/h), and isolated browser visual acceptance (`1920×1080` and `1366×768`).
- Key limitations remain single-station scope (UCI ID 492), simulated rather than confirmed physical outages, 3-seed descriptive statistics, unmatched parameter counts, and static `epoch=0` XGBoost augmentation. Future work includes multi-sensor graph forecasting, conformal prediction intervals, and probabilistic multi-horizon modeling.
