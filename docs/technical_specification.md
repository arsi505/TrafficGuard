# TrafficGuard Technical Specification & Shared Contracts

## D8 dashboard implementation note

`dashboard/app.py` is the single local Streamlit entrypoint. The eight callable pages use the service adapters in `dashboard/services/`, which call the verified `trafficguard` preprocessing, robustness, model, and result-store packages. Live inference loads only production checkpoints, uses frozen training normalization, and compares test samples to archived D7 predictions without altering them. See [dashboard architecture](dashboard_architecture.md) and [handover audit](d8_handover_audit.md).

> **Status:** Planned Architecture & Interface Contract (Established in Phase D1).  
> **Note:** Model architectures, outage simulators, and dataset preprocessing pipelines specified below are **not** implemented in Phase D1; they will be implemented in Phases D2–D6.

---

## 1. Problem Formulation

- **Task:** Univariate/multivariate-input single-step regression predicting next-hour traffic volume (`forecast_horizon = 1`, `measurement_frequency = hourly`).
- **Dataset:** Metro Interstate Traffic Volume (UCI Machine Learning Repository, Dataset ID: `492`, DOI: `10.24432/C5X60B`, License: `CC BY 4.0`).
- **Geographic Scope:** Single-location corridor (MnDOT station 301, westbound I-94 between Minneapolis and Saint Paul, Minnesota); not a city-wide network.
- **Target Variable:** `traffic_volume` (vehicles per hour).
- **Timestamp Column:** `date_time` (naive local US Central Time; preserved as-is without silent UTC conversion).
- **Provisional Historical Window:** `sequence_length = 24` hours (`28,871` total feasible `24h + 1h` contiguous samples across `40,575` consolidated unique hourly timestamps).
- **Splitting Policy:** Deterministic chronological split (`0.60` train / `0.20` validation / `0.20` test) under the **conservative within-partition window policy** (`13,620` train / `7,541` val / `7,662` test `L=24` samples) so that complete input windows and targets lie within the same partition and no future observations leak across boundaries.

### D2-Informed D3 Preprocessing Rules (Planned)

1. Load raw CSV with `keep_default_na=False` so literal `"None"` in `holiday` is preserved as `is_holiday = 0`.
2. Consolidate repeated timestamps only when `traffic_volume` agrees (`48,204` raw rows -> `40,575` unique hourly records, `0` conflicting targets observed).
3. Retain valid `traffic_volume` observations even when unused weather fields contain anomalies (`temp=0.0` or `rain_1h=9831.3`).
4. Never interpolate across real multi-hour missing periods (`11,976` absent hours) as ground-truth observations; construct forecasting windows only from contiguous hourly segments.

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

## 6. D3 Prepared Dataset & PyTorch Interface Contracts (Implemented)

- **Prepared Split Archives (`data/processed/{train,validation,test}.npz`, pickle-free):**
  - `X`: `float32` `(N, 24, 7)` — standardized `traffic_volume` at feature index `0` followed by `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `is_weekend`, `is_holiday`.
  - `y`: `float32` `(N, 1)` — standardized target `traffic_volume` at `t`.
  - `y_raw`: `float32` `(N, 1)` — original vehicles/hour target at `t`.
  - `traffic_raw`: `float32` `(N, 24)` — original unscaled historical `traffic_volume` for `[t-24 .. t-1]`.
  - `target_timestamps`, `window_start_timestamps`, `window_end_timestamps`: `datetime64[s]` `(N,)`.
- **Frozen Training Artifacts:**
  - `data/processed/scaler.json` (`TrafficVolumeScaler`, `ddof=0` population std on `24,345` training observations).
  - `data/processed/historical_profiles.json` (training-only `weekday_and_hour`, `by_hour`, `global` means and counts).
  - `data/processed/split_manifest.json` and `data/processed/preprocessing_manifest.json`.
- **PyTorch Interface (`src/trafficguard/data/dataset.py`):**
  - `TrafficGuardWindowDataset` returns `(X[idx], y[idx])` as `float32` tensors and exposes `get_record(idx)` for evaluation metadata (`y_raw`, `traffic_raw`, timestamps, deterministic `sample_id`).
  - `create_dataloader` uses `num_workers=0` default on Windows, deterministic ordering (`shuffle=False`) for validation/test, and `pin_memory` enabled only when CUDA is active.

---

## 7. D4 Robustness Implementation & Contracts (Implemented)

Implemented in `src/trafficguard/robustness/` (`patterns.py`, `imputation.py`, `reliability_features.py`, `scenarios.py`, `simulator.py`, `robust_dataset.py`, `verification.py`):

| Variant | Features (`F`) | Historical `traffic_volume` Handling | Additional Channels |
| :--- | :---: | :--- | :--- |
| **V1** | `7` | Clean training (`100%` clean); causal imputation during corrupted evaluation | None |
| **V2** | `7` | Mixed-outage training (`20%` clean / `80%` uniform over 4 principal patterns $\times$ 4 severities) + causal imputation | None |
| **V3** | `8` | Same mixed-outage & causal imputation as V2 | `observation_mask` (`1` = available, `0` = missing) |
| **V4** | `9` | Same mixed-outage & causal imputation as V2 & V3 | `observation_mask`, normalized `staleness` (`raw / 24.0`) |

### D4 Causal Reliability & Reproducibility Semantics

- **Causal Imputation:** Missing slots are masked to `NaN` in original vehicles-per-hour units, forward-filled strictly from the latest genuine observed step inside the 24-hour window, or filled at leading missing slots from `data/processed/historical_profiles.json` (`weekday_and_hour -> hour -> global_mean`), then transformed with frozen `data/processed/scaler.json`.
- **Staleness Convention:** `0` when observed (`mask == 1`); `previous + 1` when missing (`mask == 0`), starting at `1` for leading missing slots (`mask[0] == 0`), normalized by `sequence_length = 24`.
- **Scenario Registry (`21` Total):** `17` primary conditions (`clean`, `{random, early, middle, recent}_k{3,6,9,12}`) + `4` held-out generalization conditions (`two_burst_k{3,6,9,12}`).
- **Deterministic Randomization:** `SHA-256` -> `PCG64` RNG seeded separately for training (`experiment_seed`, `epoch`, `sample_id`) and fixed evaluation (`eval_seed=2026`, `partition`, `sample_id`, `scenario_id`). `TrafficGuardRobustDataset` supports `set_epoch(epoch)` and exposes `get_sample_details(idx)` separately from `__getitem__(idx)`.

---

## 8. D5 Neural Network Interfaces (Implemented)

Implemented in `src/trafficguard/models/` (`base.py`, `cnn.py`, `lstm.py`, `cnn_lstm.py`, `factory.py`, `inspection.py`):

- **Shared Interface (`TrafficForecastModel`):** Accepts `(B, 24, F)` `float32` historical tensors (`F ∈ {7, 8, 9}`) and returns `(B, 1)` standardized next-hour predictions. Validates tensor rank, `sequence_length`, `input_size`, and `float32` dtype.
- **Factory:** `build_model(architecture, version, config)` (`architecture ∈ {"cnn", "lstm", "cnn_lstm"}`, `version ∈ {"v1", "v2", "v3", "v4"}`) and `build_model_from_metadata(arch_config)` for `state_dict` checkpoint reconstruction.
- **Verified Parameter Counts (`V1/V2` → `V3` → `V4`):**
  - `TrafficCNN`: `56,129` → `56,225` → `56,321`
  - `TrafficLSTM`: `20,801` → `21,057` → `21,313`
  - `TrafficCNNLSTM`: `27,905` → `28,001` → `28,097`
- **Detailed Architecture Docs:** [docs/architectures/cnn.md](architectures/cnn.md), [docs/architectures/lstm.md](architectures/lstm.md), [docs/architectures/cnn_lstm.md](architectures/cnn_lstm.md), and [docs/model_architectures.md](model_architectures.md).

---

## 9. D6 Training, Shared Validation & Baseline Contracts (Implemented)

Implemented in `src/trafficguard/training/` and `src/trafficguard/evaluation/`:

- **Training Engine (`train_single_experiment`):** Uses `Adam(lr=0.001, weight_decay=0.0)` and normalized `MSELoss`, strictly restricted to `train` and `validation` splits (rejects `test` split access). Supports atomic `best_model.pt` / `latest_checkpoint.pt` (`weights_only=True`), RNG + DataLoader generator state capture, and interruption recovery.
- **Shared Validation Protocol (`SharedValidationProtocol`):** Fixed `7,541`-sample mixed-scenario validation set (`1,560` clean + `5,981` principal outages, `0` held-out scenarios, `validation_protocol_seed=202606`, `eval_mask_seed=2026`) plus secondary clean diagnostic; monitors `val_mixed_mae` with `EarlyStopping(patience=5, min_delta=0.0, mode="min")`.
- **Evaluation Metrics (`evaluation/metrics.py`):** Computed in vehicles/hour (`MAE`, `RMSE`, `signed_mean_error`, `relative_robustness_degradation`, `worst_case_mae`) via sample-weighted `MetricAccumulator`.
- **Conventional Baselines (`evaluation/baselines.py`):** `PersistenceBaseline`, `SeasonalAverageBaseline`, and `XGBoostTrafficBaseline` (`V1` `168` features & `V4` `216` features, native JSON serialization).
- **Detailed Training & Experiment Docs:** [docs/training_methodology.md](training_methodology.md) and [docs/experiment_protocol.md](experiment_protocol.md).

---

## 10. Robustness Evaluation Contract & Phase D7 Implemented Pipeline

Evaluation scenarios verified across `7,662` frozen test samples (`eval_seed=2026`):
- `clean` (`0` hours outage)
- `random_k{3,6,9,12}`, `early_k{3,6,9,12}`, `middle_k{3,6,9,12}`, `recent_k{3,6,9,12}` (`16` principal outage scenarios)
- `two_burst_k{3,6,9,12}` (`4` held-out unseen outage scenarios)

Implemented D7 modules (`src/trafficguard/evaluation/`):
- `experiment_runner.py` (`freeze_experiment_protocol_lock`, `run_production_training_grid`, `record_validation_model_selection`)
- `result_store.py` (pickle-free `.npz` storage under `results/predictions/` + `prediction_manifest.json`)
- `evaluator.py` (924-evaluation unified test harness across 36 neural runs + 8 baselines)
- `aggregation.py`, `robustness_analysis.py`, `ablation.py`, `statistical_analysis.py`, `visualization.py`
- **Results & D8 Integration Docs:** [docs/research_results.md](research_results.md), [docs/dashboard_integration_contract.md](dashboard_integration_contract.md)

---

## 11. D8 Interactive Application & D9 Quality Assurance

- **Streamlit Application (`dashboard/`):** Eight integrated pages (`Research Overview`, `Dataset Explorer`, `Forecasting Lab`, `Robustness Simulator`, `Model Comparison`, `Research Analytics`, `Architecture Explorer`, `System Information`) backed by production-only safe checkpoint loading (`weights_only=True`), bounded resource caching (`max_entries=6`), and isolated CSV/JSON exports.
- **Quality Assurance & Release Readiness (D9):** Independent audit suite (`scripts/run_d9_audit.py`), issue register ([qa_issue_register.md](qa_issue_register.md)), QA report ([quality_assurance_report.md](quality_assurance_report.md)), and D10 release inventory ([release_readiness.md](release_readiness.md)).
