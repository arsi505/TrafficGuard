# TrafficGuard Training Methodology & Baseline Framework (Phase D6)

Verified on: `2026-12-05`  
Packages: `src/trafficguard/training/`, `src/trafficguard/evaluation/`  
Verification artifacts: [training_verification.json](../results/metrics/training_verification.json), [training_pilot_summary.csv](../results/metrics/training_pilot_summary.csv), [training_pilot_benchmark.json](../results/metrics/training_pilot_benchmark.json), [validation_protocol_manifest.json](../results/metrics/validation_protocol_manifest.json)

---

## 1. Training Objective & Optimization

- **Optimization Objective:** Mean Squared Error (`nn.MSELoss(reduction="mean")`) computed on standardized training targets (`float32`).
- **Optimizer:** `Adam` (`learning_rate = 0.001`, `weight_decay = 0.0`) without learning-rate schedulers, mixed precision, or gradient clipping in the primary experimental configuration.
- **Epoch & Batch Structure:** Each epoch updates `TrafficGuardRobustDataset.set_epoch(epoch)` (generating deterministic epoch-specific corruption for `V2–V4`, clean only for `V1`), iterates all `13,620` training samples once (`batch_size = 128`, `107` batches/epoch, `drop_last = False`, `shuffle = True` via seeded CPU `torch.Generator`), verifies finite losses and gradients, and aggregates sample-weighted metrics (`MetricAccumulator`) in original vehicles-per-hour units using the frozen `TrafficVolumeScaler`.

---

## 2. Shared Fixed Validation Protocol

Implemented in [src/trafficguard/training/validation.py](../src/trafficguard/training/validation.py):

- **Purpose:** Ensures `V1`, `V2`, `V3`, `V4`, `cnn`, `lstm`, and `cnn_lstm` are selected under a single fair robustness-oriented objective (`validation_mixed_mae`). Even though `V1` trains on clean data only, it is evaluated on the same fixed mixed-scenario validation set as `V2–V4`.
- **Composition (`7,541` validation samples):** Assigned deterministically with `validation_protocol_seed = 202606` and D4 `eval_mask_seed = 2026`:
  - `1,560` clean windows (`20.69%`)
  - `5,981` corrupted windows (`79.31%`) distributed across the 16 principal pattern × severity combinations (`random`, `early`, `middle`, `recent` × `{3, 6, 9, 12}`), with `0` held-out `two_burst` windows.
- **Channel Parity:** `V1` and `V2` slice `[:, :, :7]` and `V3` slices `[:, :, :8]` from the canonical `V4` validation tensor, guaranteeing identical first-7 channels across all versions.
- **Secondary Diagnostic:** Fixed clean validation (`val_clean_mae`, `val_clean_rmse`) is logged every epoch for diagnostics only and never alters checkpoint selection.

---

## 3. Early Stopping, Checkpointing & Interruption Recovery

- **Early Stopping ([early_stopping.py](../src/trafficguard/training/early_stopping.py)):** Minimizes `val_mixed_mae` with `patience = 5`, `min_delta = 0.0`. Strictly lower MAE (`score < best_score`) updates the best checkpoint; ties preserve the earliest best epoch. Best model weights are restored at run completion.
- **Checkpointing ([checkpointing.py](../src/trafficguard/training/checkpointing.py)):**
  - Pilot runs isolate under `checkpoints/pilot/{arch}/{version}/seed_{seed}/`; production runs under `checkpoints/production/{arch}/{version}/seed_{seed}/`.
  - Atomic writes (`tempfile` + `os.replace`) store `best_model.pt` (`model_state_dict`, `architecture_config`, `version`, `feature_names`, `seed`, `preprocessing_fingerprint`, `validation_protocol_fingerprint`) and `latest_checkpoint.pt` (adding `optimizer_state_dict`, `completed_epoch`, `early_stopping_state`, `history_records`, and safe pure-Python/Tensor RNG states).
  - All checkpoints load with `weights_only=True` and `map_location="cpu"` and validate architecture/fingerprint compatibility.
- **Interruption Recovery:** Verified in `scripts/verify_training.py`: resuming after epoch 0 produces **bitwise-identical** weights (`max_abs_weight_diff = 0.0`) and identical validation MAE (`0.0` diff) compared with uninterrupted 2-epoch CPU training.

---

## 4. Forecasting Metrics (Original Vehicles/Hour Scale)

Implemented in [src/trafficguard/evaluation/metrics.py](../src/trafficguard/evaluation/metrics.py):

- $\text{MAE} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$
- $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$
- $\text{Signed Mean Error} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)$
- $\text{Relative Robustness Degradation (\%)} = 100 \times \frac{\text{MAE}_{\text{scenario}} - \text{MAE}_{\text{clean}}}{\text{MAE}_{\text{clean}}}$ (explicitly `None` when $\text{MAE}_{\text{clean}} = 0$).
- MAPE is intentionally omitted because the genuine dataset contains zero-volume observations. Raw regression predictions are not clipped; negative-prediction counts are tracked explicitly.

---

## 5. Conventional Baselines

Implemented in [src/trafficguard/evaluation/baselines.py](../src/trafficguard/evaluation/baselines.py):

1. **Persistence (`PersistenceBaseline`):** Predicts the latest genuinely available (`mask == 1`) value inside the 24-hour window without accessing masked values or targets.
2. **Seasonal Average (`SeasonalAverageBaseline`):** Predicts from frozen training-only `historical_profiles.json` for the target timestamp. Intentionally invariant to recent input outages.
3. **Standard XGBoost (`V1`, `168` features):** `XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, tree_method="hist", device="cpu", n_jobs=6)` trained on flattened clean `V1` windows (`(N, 24, 7) -> (N, 168)`) and serialized in native XGBoost JSON format (`xgb_model.json`).
4. **Robust XGBoost (`V4`, `216` features):** Identical hyperparameters trained on flattened `V4` windows (`(N, 24, 9) -> (N, 216)`) using a fixed `epoch = 0` mixed-outage dataset. *(Note: Unlike neural models which receive fresh deterministic masks across epochs, XGBoost trains once on a fixed epoch-0 augmented set.)*

---

## 6. Reproducibility & Limitations

- `set_global_seed(seed)` initializes Python, NumPy, PyTorch CPU, and CUDA RNGs, alongside a seeded CPU `torch.Generator` for DataLoader shuffling.
- Strict global CUDA deterministic flags (`cudnn.deterministic=True`) are not forced if they degrade kernel compatibility; CPU execution provides bitwise resume equivalence (`0.0` diff), while GPU runs target numerical equivalence.
- **Pilot Disclaimer:** All D6 pilot runs (`2` neural epochs, `30`-tree XGBoost) validate engineering behavior only and must not be cited as final experimental findings.
