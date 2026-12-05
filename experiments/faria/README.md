# Faria — Research Component Evidence Package

**Component Scope:** 1D Convolutional Neural Architecture (`TrafficCNN`), Temporal Kernel Learning Under Outages, and Computational Accuracy-Efficiency Evaluation.

---

## 1. Key Quantitative Evidence (`1D-CNN` Family & Efficiency Benchmarks)

All metrics below are directly measured on the frozen `7,662`-sample test split (`results/metrics/baseline_comparison.csv`, `trained_model_benchmark.csv`, `ablation_results.csv`) across `3` seeds `[42, 123, 2026]`:

| Version | Clean MAE | Primary Outages (16) MAE | Held-Out Two-Burst (4) MAE | Worst-Case (`recent_k12`) MAE | All 21 Scenarios MAE | Parameters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1D-CNN V1` | `256.70 ± 5.53` | `525.34 ± 20.45` | `413.66 ± 16.24` | `1525.41 ± 114.52` | `491.28 ± 18.32` | `56,129` |
| `1D-CNN V2` | `193.51 ± 1.37` | `226.54 ± 4.62` | `232.11 ± 4.09` | `291.71 ± 13.15` | `226.03 ± 3.84` | `56,129` |
| **`1D-CNN V3`** *(Rank #1 Overall)* | **`168.11 ± 8.02`** | **`195.23 ± 5.41`** | **`203.33 ± 12.66`** | **`259.25 ± 13.17`** | **`195.48 ± 6.75`** | `56,225` |
| `1D-CNN V4` | `179.50 ± 10.12` | `206.52 ± 6.17` | `215.54 ± 8.59` | `271.11 ± 3.37` | `206.95 ± 6.68` | `56,321` |

### Key Scientific Findings for 1D-CNN & Efficiency
1. **#1 Overall Accuracy (Pre-Selected on Validation & Confirmed on Test):** `1D-CNN V3` achieved the top pre-test validation ranking (`190.18 ± 2.76` `validation_mixed_mae`) AND the lowest overall 21-scenario test MAE (`195.48 ± 6.75`) and lowest worst-case MAE (`259.25 ± 13.17`) across all `44` models—outperforming `XGBoost-Robust (V4)` (`199.70 ± 2.05` overall, `203.08` primary outages).
2. **Fastest Deep Learning Inference on Both CPU & GPU:** Benchmarked cleanly (`trained_model_benchmark.csv`, seed 42 `V4`):
   - **Pure GPU (`cuda:0`, batch=128):** **`0.597 ms`** (`214,325` samples/sec; `10.32 MB` peak VRAM) vs `0.759 ms` (`LSTM`) and `1.064 ms` (`CNN-LSTM`).
   - **Pure CPU (batch=128):** **`0.894 ms`** (`143,189` samples/sec) vs `1.725 ms` (`LSTM`), `4.741 ms` (`CNN-LSTM`), and `1.245 ms` (`XGBoost-Robust`).
   - **Storage Footprint:** `231.4 KB` checkpoint (~`6.4×` smaller than `XGBoost-Robust` `1,481 KB`).
3. **Mask vs. Staleness Ablation (`V3` vs `V4`):** Adding normalized staleness (`V4`) over the mask-only schema (`V3`) did not improve `1D-CNN` (`+11.29` MAE on primary outages, `0/3` seeds), showing that shift-equivariant `Conv1d` kernels already extract recency cues from consecutive zeros in the `observation_mask` channel.

---

## 2. Core Modules & Evidence Files

- **Architecture Implementation:** `src/trafficguard/models/cnn.py` and `docs/architectures/cnn.md`.
- **Evidence Tables:** `results/metrics/trained_model_benchmark.csv`, `results/metrics/baseline_comparison.csv`, `results/metrics/ablation_results.csv`.
- **Key Figures:** `A1`, `B1`, `B2`, `C1`, `F1`, `F2` under `results/figures/experiments/`.
