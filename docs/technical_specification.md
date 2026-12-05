# TrafficGuard Technical Specification & Shared Contracts

> **Status:** Planned Architecture & Interface Contract (Established in Phase D1).  
> **Note:** Model architectures, outage simulators, and dataset preprocessing pipelines specified below are **not** implemented in Phase D1; they will be implemented in Phases D2–D6.

---

## 1. Problem Formulation

- **Task:** Univariate/multivariate-input single-step regression predicting next-hour traffic volume (`forecast_horizon = 1`, `measurement_frequency = hourly`).
- **Dataset:** Metro Interstate Traffic Volume (UCI Machine Learning Repository, Dataset ID: `492`, License: `CC BY 4.0`).
- **Target Variable:** `traffic_volume` (vehicles per hour).
- **Timestamp Column:** `date_time`.
- **Provisional Historical Window:** `sequence_length = 24` hours.
- **Splitting Policy:** Chronological split (`0.60` train / `0.20` validation / `0.20` test) to preserve temporal ordering and prevent future-to-past data leakage.

---

## 2. Feature Contracts

### 2.1 Standard Historical Features (7 Features)

All model variants receive at least the following seven historical per-timestep features:

| Index | Feature Name | Description |
| :--- | :--- | :--- |
| 1 | `traffic_volume` | Observed (or imputed/held during outage) historical traffic volume |
| 2 | `hour_sin` | Cyclical sine encoding of hour-of-day: $\sin(2\pi \cdot \text{hour} / 24)$ |
| 3 | `hour_cos` | Cyclical cosine encoding of hour-of-day: $\cos(2\pi \cdot \text{hour} / 24)$ |
| 4 | `weekday_sin` | Cyclical sine encoding of day-of-week: $\sin(2\pi \cdot \text{weekday} / 7)$ |
| 5 | `weekday_cos` | Cyclical cosine encoding of day-of-week: $\cos(2\pi \cdot \text{weekday} / 7)$ |
| 6 | `is_weekend` | Binary indicator (`1` for Saturday/Sunday, `0` otherwise) |
| 7 | `is_holiday` | Binary indicator (`1` if public holiday, `0` otherwise) |

### 2.2 Reliability Features (2 Features)

To enable missingness- and staleness-aware learning under simulated sensor outages:

| Index | Feature Name | Description |
| :--- | :--- | :--- |
| 8 | `observation_mask` | Binary indicator at timestep $t$: `1` if `traffic_volume` is directly observed, `0` if missing/outage |
| 9 | `staleness` | Elapsed time (e.g., hours or normalized steps) since the last valid sensor observation |

---

## 3. Experimental Model Configurations (V1–V4)

All architectures (`1D-CNN`, `LSTM`, `CNN-LSTM`) will be evaluated across four standardized input and training-regime configurations:

| Variant | Training Regime | Feature Count | Included Features |
| :--- | :--- | :--- | :--- |
| **V1** | Standard clean-data training | `7` | 7 standard historical features |
| **V2** | Mixed-outage training | `7` | 7 standard historical features |
| **V3** | Mixed-outage training | `8` | 7 standard historical features + `observation_mask` |
| **V4** | Mixed-outage training | `9` | 7 standard historical features + `observation_mask` + `staleness` |

---

## 4. Tensor Shape & Model Interface Contracts

### 4.1 Input Convention

- **Common Model Input Shape:** `(B, L, F)` — `Batch size × sequence length × feature count`.
  - Provisional defaults: `L = 24`, `F ∈ {7, 8, 9}`.
- **Configurable Input Dimension:** Every neural network class must accept a configurable input feature count (`num_features` / `input_size`) rather than hardcoding `7`, `8`, or `9`.
- **Channel-First Internal Adaptation:** `1D-CNN` and `CNN-LSTM` implementations accept `(B, L, F)` at their public `forward()` boundary and may internally transpose tensors (`x.transpose(1, 2)`) to `(B, F, L)` as required by `torch.nn.Conv1d`.

### 4.2 Output Convention

- **Common Model Output Shape:** `(B, 1)` — single-value regression output per sample (`output_size = 1`).
- Models must execute cleanly on whichever `torch.device` (`cpu` or `cuda`) is selected by configuration (`device: auto | cpu | cuda`).

---

## 5. Normalization vs. Evaluation Scale Contract

- **Fit Scope:** Any feature scaler and target scaler must be fitted **strictly on the training split** (`0.60` chronological partition). Validation and test splits must never influence scaling statistics.
- **Training Space:** Models train and compute optimization loss (provisional `MSE`) on **normalized targets** for numerical stability.
- **Evaluation Space:** Final validation and test predictions must be **inverse-transformed back to original vehicles-per-hour units** before computing reported forecasting metrics (`MAE`, `RMSE`) and `relative_robustness_degradation`.

---

## 6. Robustness Evaluation Contract (Planned)

Evaluation scenarios defined in `configs/default.yaml`:
- `clean_observations` (`0` hours outage)
- `random_missing_observations`
- `early_temporal_outage`
- `middle_temporal_outage`
- `recent_temporal_outage`

Provisional outage durations: `0`, `3`, `6`, `9`, and `12` hours.

Tracked metrics:
- `MAE` (vehicles/hour)
- `RMSE` (vehicles/hour)
- `Relative robustness degradation`
- `Parameter count`
- `Inference latency`
