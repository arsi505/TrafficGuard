# Faraz — Research Component Evidence Package

**Component Scope:** Pure Sequential LSTM Architecture, Temporal Dependency Learning Under Outages, and Generalization to Unseen `two_burst` Outage Patterns.

---

## 1. Key Quantitative Evidence (`LSTM` Family & Unseen `two_burst` Generalization)

All metrics below are directly measured on the frozen `7,662`-sample test split (`results/metrics/baseline_comparison.csv`, `held_out_generalization.csv`, `ablation_results.csv`) across `3` seeds `[42, 123, 2026]`:

| Version | Clean MAE | Primary Outages (16) MAE | Held-Out Two-Burst (4) MAE | Worst-Case (`recent_k12`) MAE | All 21 Scenarios MAE | Parameters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LSTM V1` | `264.06 ± 38.00` | `587.33 ± 32.60` | `420.10 ± 22.77` | `1758.88 ± 289.77` | `540.09 ± 18.80` | `20,801` |
| `LSTM V2` | `228.28 ± 35.30` | `259.32 ± 36.74` | `252.78 ± 28.74` | `362.08 ± 76.94` | `256.59 ± 35.10` | `20,801` |
| `LSTM V3` | `177.44 ± 6.95` | `205.66 ± 4.18` | `207.68 ± 8.35` | **`268.47 ± 3.70`** | `204.70 ± 5.03` | `21,057` |
| **`LSTM V4`** | **`174.17 ± 0.94`** | **`202.43 ± 3.97`** | **`201.33 ± 4.26`** | `269.49 ± 15.55` | **`200.88 ± 3.79`** | `21,313` |

### Key Scientific Findings for LSTM
1. **Unseen Two-Burst Neural Leader:** **`LSTM V4` achieves the best unseen `two_burst` generalization among all `12` neural configurations (`201.33 ± 4.26` mean MAE; `182.10` at `k=3`, `195.13` at `k=6`, `205.81` at `k=9`, `222.29` at `k=12`)**, beating `CNN-LSTM V3` (`202.96`) and `1D-CNN V3` (`203.33`), while `XGBoost-Robust (V4)` achieves `193.96 ± 2.60` overall across unseen patterns.
2. **Staleness Benefit Specific to Recurrent Modeling (`V3 -> V4`):** Unlike convolutional architectures where fixed-position filters can infer gap length from consecutive zeros in `V3`, `LSTM` gains directly from explicit normalized `staleness` (`V4`): `-3.28` MAE on clean (`2/3` seeds), `-3.23` MAE on primary outages (`2/3` seeds), and `-6.35` MAE on held-out `two_burst` (`2/3` seeds).
3. **Lightweight Sequential Footprint:** Only `21,313` parameters (`94.0 KB` checkpoint) and `0.759 ms` pure CUDA batch-128 inference (`1.725 ms` CPU).

---

## 2. Core Modules & Evidence Files

- **Architecture Implementation:** `src/trafficguard/models/lstm.py` and `docs/architectures/lstm.md`.
- **Evidence Tables:** `results/metrics/held_out_generalization.csv`, `results/metrics/ablation_results.csv`, `results/metrics/baseline_comparison.csv`.
- **Key Figures:** `A1`, `B1`, `B2`, `C1`, `D1`, `E1`, `F1` under `results/figures/experiments/`.
