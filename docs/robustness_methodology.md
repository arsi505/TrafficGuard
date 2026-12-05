# TrafficGuard Robustness Methodology (Phase D4)

Verified on: `2026-12-05`  
Package: `src/trafficguard/robustness/`  
Verification artifacts: [results/metrics/robustness_verification.json](../results/metrics/robustness_verification.json), [results/metrics/scenario_manifest.json](../results/metrics/scenario_manifest.json), [results/metrics/augmentation_benchmark.json](../results/metrics/augmentation_benchmark.json)

> **Scope Distinction:** This document specifies the implemented, tested controlled outage simulation and reliability-feature infrastructure. Forecasting accuracy comparisons across `1D-CNN`, `LSTM`, `CNN-LSTM`, and `V1–V4` remain untested hypotheses until Phases D5–D7.

---

## 1. Research Motivation

Roadside traffic detectors frequently suffer temporary dropouts or delayed packet transmission. Standard models trained only on clean historical windows often degrade when consecutive recent or mid-window observations are missing. TrafficGuard provides a controlled experimental framework comparing standard training (`V1`), mixed-outage training (`V2`), observation-mask awareness (`V3`), and joint missingness- and staleness-awareness (`V4`) across identical outage conditions and causal imputation rules.

---

## 2. Controlled Outage Simulation & Observation Masks

For a historical window of length $L = 24$ (indices $0,\dots,23$, corresponding to $[t-24, \dots, t-1]$ before target $t$), an observation mask $m \in \{0, 1\}^L$ is defined as:
$$
m_i = \begin{cases} 1, & \text{if } \text{traffic\_volume} \text{ at step } i \text{ is genuinely available}, \\ 0, & \text{if artificially withheld during controlled simulation}. \end{cases}
$$

### Missingness Severities
- `0` hours (`0.0%`): Clean condition
- `3` hours (`12.5%`)
- `6` hours (`25.0%`)
- `9` hours (`37.5%`)
- `12` hours (`50.0%`)

### Temporal Outage Placements (Zero-Based Indices)
- **Clean:** All `24` steps available ($m = \mathbf{1}$).
- **Early Contiguous Outage:** Withholds $[0, k)$ (`k` hours).
- **Middle Contiguous Outage:** Withholds $[\lfloor(L-k)/2\rfloor, \lfloor(L-k)/2\rfloor + k)$ (`k` hours).
- **Recent Contiguous Outage:** Withholds $[L - k, L)$ (`k` hours).
- **Random Missingness:** Selects exactly $k$ distinct indices uniformly without replacement (`k` missing hours; non-contiguous in general).
- **Held-Out Two-Burst Outage (`two_burst`):** Splits $k \in \{3, 6, 9, 12\}$ into two positive contiguous blocks $b_1 + b_2 = k$ separated by at least one available observation ($m_j = 1$). Reserved strictly for generalization testing and excluded from mixed-outage training. *(Note: Individual masks sampled under `random` missingness may coincidentally resemble two-burst patterns; only the structured generator is held out.)*

This defines **21 registered conditions**: `17` primary conditions (`1` clean + `4` principal patterns $\times$ `4` severities) and `4` held-out two-burst conditions.

---

## 3. Causal Imputation & Historical Fallback

Outage corruption and imputation operate strictly in original vehicles-per-hour units using `traffic_raw` before applying the frozen training `TrafficVolumeScaler`:

1. **Masking:** Missing indices ($m_i = 0$) are replaced with `NaN` so artificially hidden ground truth never enters imputation.
2. **Causal Forward-Fill:** Iterating chronologically ($i = 0 \to L-1$):
   - If $m_i = 1$: retain genuine measurement and update `last_genuine`.
   - If $m_i = 0$ and `last_genuine` exists: fill with `last_genuine`.
   - If $m_i = 0$ with **no preceding genuine observation** (leading outage): query frozen `data/processed/historical_profiles.json` using the missing hour's timestamp via the training-only hierarchy:
     1. `weekday_and_hour_average`
     2. `hour_of_day_average`
     3. `global_training_mean` (`3262.32`)
3. **Strict Causality Invariant:** Imputed fallback values never update `last_genuine`, and no backward-filling, bidirectional interpolation, future-step values, or prediction targets are ever accessed.

---

## 4. Staleness Definition & Leading-Outage Convention

Staleness $s_i$ counts elapsed nominal hourly steps since the last genuinely observed measurement within the visible $L$-hour window:
$$
s_i = \begin{cases} 0, & \text{if } m_i = 1, \\ s_{i-1} + 1, & \text{if } m_i = 0 \text{ and } i > 0, \\ 1, & \text{if } m_0 = 0 \text{ (leading outage start)}. \end{cases}
$$
- **Examples:** `[1, 1, 0, 0, 0, 1] -> [0, 0, 1, 2, 3, 0]`; `[0, 0, 0, 1, 1, 0] -> [1, 2, 3, 0, 0, 1]`.
- **Normalization:** Model inputs use $\tilde{s}_i = s_i / L$ (`s_i / 24.0`), keeping staleness bounded in $[0, 1]$ without fitting parameters on validation/test data.
- **Leading-Outage Limitation:** When $m_0 = 0$, $s_i$ reflects elapsed missing steps from the start of the 24-hour input window rather than physical elapsed time since an unknown prior observation outside the window boundary.

---

## 5. Experimental Configurations (V1–V4) & Mixed-Outage Training

| Version | Training Distribution | Features ($F$) | Ordered Schema |
| :--- | :--- | :---: | :--- |
| **V1** | Clean only (`100%` clean) | `7` | `traffic_volume`, `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `is_weekend`, `is_holiday` |
| **V2** | Mixed-outage (`20%` clean / `80%` uniform over 4 principal patterns $\times$ 4 severities) | `7` | Same 7 standard features (with causal imputation) |
| **V3** | Same mixed-outage distribution as V2 | `8` | V2 + `observation_mask` |
| **V4** | Same mixed-outage distribution as V2 & V3 | `9` | V3 + `staleness` ($\tilde{s}_i$) |

Calendar channels (`1..6`) remain untouched during corruption (preserving the D3-documented midnight-only holiday label limitation). Evaluation uses identical causal imputation and fixed scenario masks across `V1–V4` and across all neural architectures.

---

## 6. Deterministic Randomization, Fairness & Leakage Prevention

- **Process-Independent Seeds:** `derive_rng(namespace, *parts)` hashes inputs with `SHA-256` to seed `numpy.random.PCG64`, avoiding Python's randomized `hash()`.
- **Namespaces:**
  - Training scenario/mask: `(experiment_seed, epoch, sample_id, config)` — varies across epochs via `set_epoch(epoch)` while matching bit-for-bit across `V2`, `V3`, and `V4`.
  - Evaluation mask: `(eval_seed=2026, partition, sample_id, scenario_id)` — fixed across all models and versions, independent of DataLoader iteration order or targets.
- **Adversarial Verification:** Tests A–H in [tests/unit/test_causal_leakage.py](../tests/unit/test_causal_leakage.py) prove hidden-value independence, future-observation independence, target independence, evaluation-data invariance, leading-outage fallback correctness, cross-version `V2–V4` parity, held-out isolation, and intact D3 checksums.
