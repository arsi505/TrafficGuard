# TrafficGuard Phase D7 Research Results & Empirical Synthesis

**Execution Scope:** `36` neural production runs (`3` architectures × `4` versions × `3` seeds `[42, 123, 2026]`) + `8` baseline definitions (`persistence`, `seasonal_average`, `xgboost_standard` × 3 seeds, `xgboost_robust` × 3 seeds) evaluated over all `21` scenarios (`17` primary + `4` held-out `two_burst`) on the frozen `7,662`-sample test partition (`924` evaluations; `7,079,688` logical predictions).  
**Protocol Lock:** `results/metrics/experiment_protocol_lock.json`  
**Pre-Test Validation Winner:** `results/metrics/validation_model_selection.json` (`1D-CNN V3`, `190.18 ± 2.76` `validation_mixed_mae`)  
**Verification Report:** `results/metrics/experiment_verification.json` (`19/19` integrity checks passed)

---

## 1. Executive Summary & Pre-Test Selection Consistency

1. **Validation Selection vs. Final Test Outcome:** Selected strictly prior to viewing `data/processed/test.npz`, `1D-CNN V3` achieved the lowest shared mixed-outage validation MAE (`190.18 ± 2.76` vehicles/hour) and also achieved the lowest overall 21-scenario test MAE among all `44` evaluated models (`195.48 ± 6.75` vehicles/hour; `168.11 ± 8.02` clean, `195.23 ± 5.41` primary outages, `203.33 ± 12.66` held-out `two_burst`).
2. **Standard V1 Failure Under Outages:** Clean-trained V1 neural models (`491.28–540.09` overall MAE; `1525.41–2036.79` worst-case on `recent_k12`) and `XGBoost-Standard V1` (`151.11` clean MAE degrading to `596.32` primary outages and `2051.58` worst-case on `recent_k12`) fail catastrophically when recent observations disappear.
3. **Reliability-Aware Gains (`V1 -> V2 -> V3 -> V4`):** Mixed-outage training (`V2`) and explicit `observation_mask` channels (`V3`) produce `3/3` seed-consistent reductions across every architecture and condition slice (`-57.80%` to `-62.76%` overall MAE reduction from `V1` to `V4`). Adding explicit `staleness` (`V4`) improves `LSTM` (`205.66 -> 202.43` primary outages, `207.68 -> 201.33` held-out `two_burst`, `2/3` seeds), whereas on `1D-CNN` and `CNN-LSTM`, `V3` (mask-only) outperforms `V4` (`+11.29` and `+6.65` primary outage MAE delta for `V3 -> V4`, `0/3` seeds).

---

## 2. Master Model Comparison Table (`Mean ± SD` across 3 seeds, Vehicles/Hour)

Source: `results/metrics/baseline_comparison.csv` and `results/metrics/test_macro_summary.csv`. Single-run non-parametric baselines report exact deterministic point values (`n=1`).

| Rank (21-Scen MAE) | Model Family | Version | Clean MAE | Primary Outages MAE (16) | Held-Out Two-Burst MAE (4) | Worst-Case MAE | All 21 Scenarios MAE | All 21 Scenarios RMSE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **1D-CNN** *(Val Winner)* | `V3` | `168.11 ± 8.02` | `195.23 ± 5.41` | `203.33 ± 12.66` | `259.25 ± 13.17` | **`195.48 ± 6.75`** | `296.81 ± 6.61` |
| **2** | **XGBoost-Robust** | `V4` | `168.67 ± 1.87` | `203.08 ± 1.95` | **`193.96 ± 2.60`** | `275.98 ± 6.83` | `199.70 ± 2.05` | `319.17 ± 1.14` |
| **3** | **LSTM** | `V4` | `174.17 ± 0.94` | `202.43 ± 3.97` | `201.33 ± 4.26` | `269.49 ± 15.55` | `200.88 ± 3.79` | `306.96 ± 4.45` |
| **4** | **CNN-LSTM** | `V3` | `175.22 ± 6.53` | `203.17 ± 5.51` | `202.96 ± 9.02` | `266.09 ± 6.88` | `201.80 ± 6.23` | `311.86 ± 15.42` |
| **5** | **LSTM** | `V3` | `177.44 ± 6.95` | `205.66 ± 4.18` | `207.68 ± 8.35` | `268.47 ± 3.70` | `204.70 ± 5.03` | `314.07 ± 8.54` |
| **6** | **1D-CNN** | `V4` | `179.50 ± 10.12` | `206.52 ± 6.17` | `215.54 ± 8.59` | `271.11 ± 3.37` | `206.95 ± 6.68` | `315.53 ± 4.11` |
| **7** | **CNN-LSTM** | `V4` | `180.50 ± 11.18` | `209.82 ± 11.35` | `206.21 ± 12.05` | `271.82 ± 19.89` | `207.74 ± 11.46` | `314.81 ± 18.98` |
| **8** | **1D-CNN** | `V2` | `193.51 ± 1.37` | `226.54 ± 4.62` | `232.11 ± 4.09` | `291.71 ± 13.15` | `226.03 ± 3.84` | `353.43 ± 4.51` |
| **9** | **CNN-LSTM** | `V2` | `209.20 ± 9.30` | `239.56 ± 6.17` | `237.06 ± 9.08` | `317.95 ± 7.50` | `237.64 ± 6.86` | `373.71 ± 5.15` |
| **10** | **LSTM** | `V2` | `228.28 ± 35.30` | `259.32 ± 36.74` | `252.78 ± 28.74` | `362.08 ± 76.94` | `256.59 ± 35.10` | `406.88 ± 69.17` |
| **11** | **Seasonal Average** | `profiles` | `284.31` | `284.31` | `284.31` | `284.31` | `284.31` | `508.60` |
| **12** | **1D-CNN** | `V1` | `256.70 ± 5.53` | `525.34 ± 20.45` | `413.66 ± 16.24` | `1525.41 ± 114.52` | `491.28 ± 18.32` | `660.39 ± 14.23` |
| **13** | **XGBoost-Standard** | `V1` | **`151.11 ± 0.00`** | `596.32 ± 0.00` | `310.94 ± 0.00` | `2051.58 ± 0.00` | `520.76 ± 0.00` | `774.56 ± 0.00` |
| **14** | **CNN-LSTM** | `V1` | `198.90 ± 56.15` | `602.04 ± 65.06` | `375.44 ± 22.39` | `2036.79 ± 362.35` | `539.68 ± 43.11` | `755.75 ± 71.98` |
| **15** | **LSTM** | `V1` | `264.06 ± 38.00` | `587.33 ± 32.60` | `420.10 ± 22.77` | `1758.88 ± 289.77` | `540.09 ± 18.80` | `727.20 ± 23.89` |
| **16** | **Persistence** | `V1_mask` | `585.01` | `1156.13` | `749.38` | `3179.00` | `1051.45` | `1368.38` |

---

## 3. Research Question Synthesis (RQ1–RQ5)

### RQ1: Neural Architectures (`1D-CNN` vs `LSTM` vs `CNN-LSTM`) Under Clean & Outage Regimes
- Across `V3` (mask-aware), **`1D-CNN V3`** leads cleanly across overall MAE (`195.48`), clean MAE (`168.11`), and primary outages (`195.23`), followed by `CNN-LSTM V3` (`201.80`) and `LSTM V3` (`204.70`).
- Across `V4` (mask + staleness), **`LSTM V4`** is the strongest V4 architecture (`200.88 ± 3.79` overall; `174.17 ± 0.94` clean; `201.33 ± 4.26` held-out), followed by `1D-CNN V4` (`206.95 ± 6.68`) and `CNN-LSTM V4` (`207.74 ± 11.46`). Pairwise across seeds (`research_findings.json`), `CNN-LSTM V4` vs `LSTM V4` yields `+7.39 ± 12.72` MAE on primary outages (`1/3` seed wins for `CNN-LSTM V4`) and `+3.30 ± 14.00` vs `1D-CNN V4` (`2/3` seed wins for `CNN-LSTM V4`).
- Under standard clean training (`V1`), `CNN-LSTM V1` exhibits the strongest clean MAE (`198.90`, though with `± 56.15` seed variance) and suffers the largest `recent_k12` collapse (`2036.79 ± 362.35`).

### RQ2: Seed-Matched Paired Ablation Study (`V1 -> V2 -> V3 -> V4`)
Source: `results/metrics/ablation_results.csv` (paired over `seeds = [42, 123, 2026]`). Negative `Δ MAE` denotes accuracy improvement.

| Slice | Arch | `V1 -> V2` (Mixed Train) | `V2 -> V3` (+Mask) | `V3 -> V4` (+Staleness) | `V1 -> V4` (Total) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Primary Outages (16)** | `1D-CNN` | `-298.81` (`3/3`) | `-31.31` (`3/3`) | `+11.29` (`0/3`) | `-318.82` (`-60.6%`, `3/3`) |
| **Primary Outages (16)** | `LSTM` | `-328.02` (`3/3`) | `-53.66` (`3/3`) | **`-3.23` (`2/3`)** | `-384.90` (`-65.4%`, `3/3`) |
| **Primary Outages (16)** | `CNN-LSTM` | `-362.48` (`3/3`) | `-36.39` (`3/3`) | `+6.65` (`0/3`) | `-392.22` (`-64.9%`, `3/3`) |
| **Severe `recent_k12`** | `1D-CNN` | `-1251.61` (`3/3`) | `-15.03` (`3/3`) | `+12.34` (`1/3`) | `-1254.30` (`-82.2%`, `3/3`) |
| **Severe `recent_k12`** | `LSTM` | `-1413.80` (`3/3`) | `-76.62` (`3/3`) | `+1.02` (`1/3`) | `-1489.40` (`-84.3%`, `3/3`) |
| **Severe `recent_k12`** | `CNN-LSTM` | `-1732.83` (`3/3`) | `-37.87` (`3/3`) | `+2.62` (`2/3`) | `-1768.08` (`-86.6%`, `3/3`) |
| **Held-Out Two-Burst (4)** | `1D-CNN` | `-181.55` (`3/3`) | `-28.79` (`3/3`) | `+12.21` (`1/3`) | `-198.12` (`-47.8%`, `3/3`) |
| **Held-Out Two-Burst (4)** | `LSTM` | `-167.32` (`3/3`) | `-45.10` (`3/3`) | **`-6.35` (`2/3`)** | `-218.77` (`-52.0%`, `3/3`) |
| **Held-Out Two-Burst (4)** | `CNN-LSTM` | `-138.38` (`3/3`) | `-34.10` (`3/3`) | `+3.26` (`0/3`) | `-169.23` (`-44.9%`, `3/3`) |

**Key Ablation Takeaway:**
- **Mixed-outage training (`V2`)** accounts for the dominant robustness gain, cutting outage errors by `55.96%–59.80%` across all architectures (`3/3` seeds).
- **Explicit observation masks (`V3`)** deliver an additional `13.78%–19.59%` MAE drop across primary outages (`3/3` seeds) AND `12.39%–16.92%` drop on unseen held-out `two_burst` outages (`3/3` seeds), proving models benefit substantially from knowing *which* hours are genuine observations versus causally imputed fallbacks.
- **Normalized staleness (`V4`)** exhibits architecture-dependent utility: it improves `LSTM` cleanly (`-3.28` clean, `-3.23` primary outages, `-6.35` held-out, `2/3` seeds) where recurrent state tracks elapsed time without global index awareness, whereas fixed-window `1D-CNN` and `CNN-LSTM` models (`V3` > `V4`) already encode position implicitly over the 24-hour mask vector and lose slightly when adding the 9th channel under the fixed 30-epoch budget.

### RQ3: Outage Position (`early`, `middle`, `recent`, `random`) & Severity (`k = 3, 6, 9, 12`)
Source: `results/metrics/outage_position_analysis.csv` and `results/metrics/severity_analysis.csv`.

1. **Temporal Recency Dominance:** Errors remain near clean levels for `early` and `middle` outages (e.g., `1D-CNN V3`: `168.11` clean, `170.74` `early_k12` `+1.56%`, `174.97` `middle_k12` `+4.11%`), increase moderately under `random` dropouts (`221.32` `random_k12` `+31.69%`), and peak under contiguous `recent` outages adjacent to the target hour (`258.76` `recent_k12` `+54.43%`).
2. **Slope Per Missing Hour:** In `V1` neural models and `XGBoost-Standard`, MAE grows steeply at `+34.9 to +82.2` vehicles/hour per missing observation (`+164%` to `+387%` degradation at `k=12`). In `V3`/`V4` models, the primary-outage slope flattens to **`+3.05 to +3.19` vehicles/hour per missing step** at `k=12` (`+20.85%` to `+22.95%` degradation vs clean).

### RQ4: Unseen Held-Out `two_burst` Generalization
Source: `results/metrics/held_out_generalization.csv`.

- **Zero-Exposure Protocol:** All `two_burst_k{3,6,9,12}` patterns were excluded from training augmentation and shared validation.
- All `V3`/`V4` neural models and `XGBoost-Robust V4` generalize smoothly without collapse:
  - `XGBoost-Robust (V4)` achieves the lowest unseen `two_burst` MAE across all durations (`178.56 -> 210.82`, mean `193.96 ± 2.60`).
  - Among neural architectures, **`LSTM V4`** achieves the lowest unseen mean MAE (`201.33 ± 4.26`: `182.10` at `k=3` to `222.29` at `k=12`), closely followed by `CNN-LSTM V3` (`202.96 ± 9.02`) and `1D-CNN V3` (`203.33 ± 12.66`).

### RQ5: Conventional Baselines & Computational Efficiency Trade-Offs
Source: `results/metrics/trained_model_benchmark.csv` and `results/metrics/baseline_comparison.csv`.

| Model | Params / Trees | Artifact Size (KB) | CPU Pure Batch-128 (ms) | CUDA Pure Batch-128 (ms) | Feat Prep Batch-128 (ms) | Peak VRAM (MB) | All-21 MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1D-CNN V4` (`V3` similar) | `56,321` | `231.4 KB` | **`0.894 ms`** | **`0.597 ms`** | `0.484 ms` | `10.32 MB` | `206.95` (`V3`: **`195.48`**) |
| `LSTM V4` | **`21,313`** | `94.0 KB` | `1.725 ms` | `0.759 ms` | `0.484 ms` | `33.47 MB` | `200.88` |
| `CNN-LSTM V4` | `28,097` | `121.3 KB` | `4.741 ms` | `1.064 ms` | `0.484 ms` | `34.44 MB` | `207.74` (`V3`: `201.80`) |
| `XGBoost-Robust V4` | `300 trees` | `1,481.0 KB` | `1.245 ms` | N/A (CPU hist) | `0.484 ms` | N/A | `199.70` |
| `XGBoost-Standard V1` | `300 trees` | `1,637.9 KB` | `1.984 ms` | N/A (CPU hist) | `0.484 ms` | N/A | `520.76` |
| `Persistence` | `0` | `0.0 KB` | `0.661 ms` | N/A (CPU) | `0.000 ms` | N/A | `1051.45` |
| `Seasonal Average` | `168 bins` | `26.9 KB` | `0.301 ms` | N/A (CPU) | `0.000 ms` | N/A | `284.31` |

- **`1D-CNN` vs `XGBoost-Robust`:** `1D-CNN V3` beats `XGBoost-Robust` on 21-scenario MAE (`195.48` vs `199.70`), RMSE (`296.81` vs `319.17`), artifact footprint (`~231 KB` vs `1,481 KB`, `~6.4×` smaller), and batch latency (`0.894 ms` CPU / `0.597 ms` CUDA vs `1.245 ms` CPU).

---

## 4. Temporal Error Decomposition & Limitations

Source: `results/metrics/error_analysis.csv` and `results/metrics/research_findings.json`.

- **Worst-Window Inspection (`cnn_lstm_V4_seed42`):** The largest absolute test errors occur on anomalous holiday mornings and winter weather disruptions combined with 12-hour recent outages—specifically **`2018-07-04 07:00`** (July 4th holiday: true `1128`, predicted `5648.6`), **`2017-11-23 07:00`** (Thanksgiving morning: true `991`, predicted `5406.0`), and **`2018-01-01 07:00`** (New Year's Day morning: true `677`, predicted `5043.4`). Because `TrafficGuard`'s raw feature pipeline uses binary holiday flags (`t-24..t-1`) for the *historical window* without injecting future holiday labels or weather forecasts at target hour `t`, severe 12-hour pre-holiday morning outages fall back toward typical weekday seasonal priors (`~5000+` vehicles/hour).
- **Autocorrelation Safeguard:** Because `test.npz` consists of `7,662` stride-1 hourly sliding windows (23h overlap between consecutive windows), all primary statistical inferences use seed-level summaries (`N=3` paired seeds `[42, 123, 2026]`, sample SD `ddof=1`, and exact seed win counts) rather than invalid independent-sample p-values over `N=7,662`. Stride-24 non-overlapping sensitivity slices are also archived in `results/metrics/error_analysis.csv`.

---

## 5. Generated Research Figures Index (`results/figures/experiments/`)

1. **Group A:** `A1_v4_validation_convergence`, `A2_cnn_lstm_v1_v4_clean_vs_mixed_val`
2. **Group B:** `B1_architecture_v1_vs_v4_macro_comparison`, `B2_architecture_version_heatmap`
3. **Group C:** `C1_severity_degradation_curves`, `C2_outage_position_impact_v4`
4. **Group D:** `D1_ablation_paired_deltas`
5. **Group E:** `E1_held_out_two_burst_generalization`
6. **Group F:** `F1_baseline_comparison`, `F2_accuracy_efficiency_pareto`
7. **Group G:** `G1_forecast_case_studies`
8. **Group H:** `H1_hourly_error_profile`

All 12 figures are saved in both **300 DPI PNG** and **SVG** vector formats and indexed in `results/metrics/figure_manifest.json`.
