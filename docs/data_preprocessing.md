# TrafficGuard Production Data Preprocessing (Phase D3)

Verified on: `2026-12-05`  
Pipeline entrypoint: [scripts/prepare_dataset.py](../scripts/prepare_dataset.py)  
Manifest: [data/processed/preprocessing_manifest.json](../data/processed/preprocessing_manifest.json)

---

## 1. Input Dataset & Integrity

- **Source Archive:** `data/raw/Metro_Interstate_Traffic_Volume.csv.gz`
- **Expected & Verified SHA-256:** `0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07`
- **Raw Records:** `48,204` rows across `9` columns (read with `keep_default_na=False` so literal `"None"` in `holiday` is preserved).

---

## 2. Cleaning Decisions & Consolidation

Implemented in [src/trafficguard/data/preprocessing.py](../src/trafficguard/data/preprocessing.py):

1. **Structural & Value Validation:** Validate all 9 expected columns, parse `date_time` explicitly, and verify finite non-negative `traffic_volume` (`0` invalid timestamps, `0` invalid traffic targets).
2. **Exact Deduplication:** Remove `17` exact duplicate rows (`48,204 → 48,187`).
3. **Timestamp Consolidation:** Group remaining repeated timestamps (`5,445` groups, `0` conflicting `traffic_volume` groups) into `40,575` unique chronological hourly records. Any future conflicting target group is logged and excluded rather than averaged.
4. **Holiday Discrepancy Policy:** Repeated groups are checked for holiday disagreement (`0` found in the UCI dataset). For general inputs, non-`"None"` labels take precedence over `"None"`, breaking ties lexicographically and logging the discrepancy.
5. **Retained Valid Traffic:** Keep `2` valid zero-volume hours (`2016-07-23 18:00` and `23:00`), legitimate peak volumes (up to `7,280`), and valid traffic rows coinciding with unused weather anomalies (`temp = 0.0 K`, `rain_1h = 9831.3`).
6. **No Synthetic Imputation:** Absent hourly timestamps (`11,976` slots) are never interpolated in ground truth.
7. **Interim Output:** Written to `data/interim/traffic_cleaned.csv` (`40,575` rows; columns: `date_time`, `traffic_volume`, `holiday`, `is_holiday`, `segment_id`).

---

## 3. Timestamp Policy & Daylight-Saving Limitations

- Source timestamps are naive local US Central Time (`America/Chicago`) without UTC offsets.
- Nominal 1-hour spacing (`diff == 1 hour`) defines `2,589` contiguous `segment_id` runs (`assign_continuous_segments`).
- Timestamps are not silently localized or converted to UTC; therefore, nominal hourly continuity around spring-forward / fall-back DST dates may not equal physical elapsed UTC time.

---

## 4. Chronological Splitting Policy

Implemented in [src/trafficguard/data/splitting.py](../src/trafficguard/data/splitting.py) and frozen in [data/processed/split_manifest.json](../data/processed/split_manifest.json):

| Partition | Ratio | Eligible Timestamps | Date Range | Conservative `L=24` Samples |
| :--- | ---: | ---: | :--- | ---: |
| **Train** | `0.60` | `24,345` | `2012-10-02T09:00:00` → `2016-11-20T05:00:00` | `13,620` |
| **Validation** | `0.20` | `8,115` | `2016-11-20T06:00:00` → `2017-10-26T17:00:00` | `7,541` |
| **Test** | `0.20` | `8,115` | `2017-10-26T18:00:00` → `2018-09-30T23:00:00` | `7,662` |
| **Total** | `1.00` | `40,575` | `2012-10-02T09:00:00` → `2018-09-30T23:00:00` | `28,823` |

Every input window `[t-24 .. t-1]` and target `t` lies strictly inside the same partition.

---

## 5. Calendar Feature Equations & Ordering

Implemented in [src/trafficguard/data/features.py](../src/trafficguard/data/features.py) in strict order:

1. `traffic_volume` (standardized in `X`; raw vehicles/hour preserved in `traffic_raw` and `y_raw`)
2. `hour_sin = sin(2π × hour / 24)`
3. `hour_cos = cos(2π × hour / 24)`
4. `weekday_sin = sin(2π × weekday / 7)` (`Monday = 0` .. `Sunday = 6`)
5. `weekday_cos = cos(2π × weekday / 7)`
6. `is_weekend = 1` for Saturday/Sunday, else `0`
7. `is_holiday = 0` for `"None"`, else `1`

**Holiday Limitation:** Empirical inspection shows all `53` consolidated holiday records (and all `61` raw holiday rows) carry non-`"None"` labels **exclusively at hour `0` (`00:00:00`)**, with hours `01:00–23:00` on those dates labeled `"None"`. TrafficGuard preserves the historical dataset-provided indicator without fabricating an external calendar.

---

## 6. Training-Only Standardization & Historical Fallback Profiles

Implemented in [src/trafficguard/data/scaling.py](../src/trafficguard/data/scaling.py):

- **Scaler (`data/processed/scaler.json`):** Fitted exclusively on the `24,345` unique training observations using population standard deviation (`ddof = 0`):
  - `training_mean = 3262.318710207435`
  - `training_std = 1991.1560727537096`
  - Forward: `z = (x - μ) / σ` | Inverse: `x = z × σ + μ`
- **Historical Fallback Profiles (`data/processed/historical_profiles.json`):** Computed exclusively from training observations (`24,345` rows) for D4 causal fallbacks using the deterministic hierarchy:
  1. `weekday_and_hour_average` (`168` weekday×hour buckets)
  2. `hour_of_day_average` (`24` hourly buckets)
  3. `global_training_mean` (`3262.3187`)

---

## 7. Sliding-Window Construction & Artifact Schema

Implemented in [src/trafficguard/data/windowing.py](../src/trafficguard/data/windowing.py) and loaded via [src/trafficguard/data/dataset.py](../src/trafficguard/data/dataset.py):

- **Window & Horizon:** `sequence_length = 24`, `forecast_horizon = 1`, `stride = 1` within identical `segment_id` and exact `3600s` steps.
- **Prepared Archives:** `data/processed/train.npz`, `data/processed/validation.npz`, `data/processed/test.npz` (loaded with `allow_pickle=False`):
  - `X`: `float32`, `(N, 24, 7)`
  - `y`: `float32`, `(N, 1)` (standardized target)
  - `y_raw`: `float32`, `(N, 1)` (vehicles/hour target)
  - `traffic_raw`: `float32`, `(N, 24)` (genuine unscaled traffic history for D4)
  - `target_timestamps`: `datetime64[s]`, `(N,)`
  - `window_start_timestamps`: `datetime64[s]`, `(N,)`
  - `window_end_timestamps`: `datetime64[s]`, `(N,)`

---

## 8. Leakage Prevention & Reproducibility

- Ten dedicated leakage tests ([tests/unit/test_data_leakage.py](../tests/unit/test_data_leakage.py)) verify target exclusion from inputs, strict temporal precedence, zero cross-partition windows, scaler/profile invariance under val/test perturbations, and non-imputation across gaps.
- Repeated runs of `scripts/prepare_dataset.py` produce an identical `scientific_fingerprint_sha256` (`464679c47e167877d4225d8f83dbcd082e2a916ea1859b5af7e52be0371d402b`) and identical NPZ/JSON checksums.
