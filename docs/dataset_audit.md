# TrafficGuard Dataset Audit Report (Phase D2)

Verified on: `2026-12-05`  
Machine-readable artifact: [results/metrics/data_audit.json](../results/metrics/data_audit.json)

---

## 1. Official Dataset Documentation & Provenance

- **Dataset:** Metro Interstate Traffic Volume (UCI Machine Learning Repository, ID `492`)
- **Creator & Year:** John Hogue (`2019`)
- **DOI:** `10.24432/C5X60B`
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Citation:** Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B.
- **Geographic Scope:** Hourly westbound Interstate 94 traffic volume from **MnDOT automatic traffic recorder station 301**, located between Minneapolis and Saint Paul, Minnesota. This is a **single-location corridor dataset**, not a city-wide road network.
- **Expected Reference Count:** `48,204` records.
- **Timezone Documentation:** Local Minnesota time (US Central Time, `America/Chicago`), without explicit UTC offsets and subject to daylight saving time (DST) transitions.
- **Acquired Archive:** `data/raw/metro+interstate+traffic+volume.zip` (`405,547` bytes, SHA-256: `b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768`)
- **Acquired Dataset File:** `data/raw/Metro_Interstate_Traffic_Volume.csv.gz` (`405,373` bytes, SHA-256: `0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07`)

---

## 2. Independently Measured Findings

### 2.1 Dimensions & Schema

- **Raw Row Count:** `48,204`
- **Column Count:** `9` (`holiday`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `date_time`, `traffic_volume`) — exact schema and column-order match.
- **In-Memory Footprint:** `5,383,891` bytes (`5.1345 MB`).
- **Date Range:** `2012-10-02T09:00:00` to `2018-09-30T23:00:00` (`52,550.0` hours / `2,189.58` days).

### 2.2 Missing Values & Categorical Semantics

- **Nulls, Empty Strings, Non-Numeric Entries, Infinites, Invalid Timestamps:** `0` across all 9 columns when parsed with `keep_default_na=False`.
- **`holiday == "None"` Semantics:** Occurs `48,143` times (`99.87%` of raw rows) alongside 11 named holidays (`61` rows). Literal `"None"` denotes a **non-holiday** observation and is preserved as a valid categorical label rather than coerced to `NaN`.

### 2.3 Duplicates & Repeated Timestamps

| Metric | Measured Value |
| :--- | ---: |
| Exact duplicate excess rows (`duplicated(keep="first")`) | `17` |
| Exact duplicate involved rows (`duplicated(keep=False)`) | `34` |
| Unique valid timestamps | `40,575` |
| Repeated timestamp groups (`count > 1`) | `5,445` |
| Rows in repeated timestamp groups | `13,074` |
| Repeated groups with **identical** `traffic_volume` | `5,445` (`100%` of repeated groups) |
| Repeated groups with **conflicting** `traffic_volume` | `0` |
| Repeated groups with weather-field differences | `5,430` |

Weather differences among repeated-timestamp groups occur primarily in `weather_description` (`5,386` groups) and `weather_main` (`5,349` groups), plus minor differences in `temp` (`78`), `clouds_all` (`32`), and `rain_1h` (`9`), while `traffic_volume` is **100% consistent** across every repeated-timestamp group. Consolidating repeated timestamps cleanly yields **`40,575`** unique hourly observations without target ambiguity.

### 2.4 Temporal Continuity & Missing Periods

Measured on the `40,575` unique hourly timestamps (all on exact `:00:00` hour boundaries; `0` off-hour records):

- **Expected Nominal Hourly Grid:** `52,551` slots (`2012-10-02 09:00` through `2018-09-30 23:00` inclusive)
- **Absent Hourly Timestamps:** `11,976` (`22.79%`)
- **Consecutive Intervals:** `37,986` equal to `1h`; `2,588` exceeding `1h`; `0` below `1h`
- **Contiguous Observation Segments:** `2,589` segments (`min = 1h`, `median = 2.0h`, `mean = 15.67h`, `max = 1,915h`; `173` segments `>= 25h`; `91` segments `>= 73h`)
- **Contiguous Missing Periods:** `2,588` gap episodes (`min = 1h`, `median = 1.0h`, `mean = 4.63h`, `max = 7,386h`)
  - Duration buckets: `1h`: `2,192` | `2-3h`: `260` | `4-6h`: `60` | `7-12h`: `47` | `13-24h`: `18` | `25-72h`: `6` | `>72h`: `5`
  - Longest gap: `7,386` missing hours from `2014-08-08T02:00:00` to `2015-06-11T19:00:00` (spanning late 2014 through mid-2015).

### 2.5 Numerical Quality

- **Clearly Invalid Unused Weather Values:** `temp == 0.0 K` in `10` rows (`2014-01-31 03:00–06:00` and `2014-02-02 03:00–08:00`). No negative rain/snow or out-of-range `[0, 100]` cloud cover.
- **Suspicious Unused Weather Outlier:** `rain_1h == 9831.3 mm` in `1` row (`2016-07-11 17:00:00`, where `traffic_volume == 5535`).
- **Traffic Volume Validity:** `0` negative or non-finite values; `2` zero-volume rows (`2016-07-23 18:00:00` and `2016-07-23 23:00:00`). High-traffic observations (`> p99 = 6,701.97`, max `7,280`) reflect legitimate peak I-94 commuter volume rather than errors.

### 2.6 Traffic Volume Statistics (Raw vs. Consolidated)

| View | Count | Min | Q1 (25%) | Median | Mean | Q3 (75%) | Max | Std | Zeros |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw Rows** | `48,204` | `0` | `1,193.0` | `3,380.0` | `3,259.82` | `4,933.0` | `7,280` | `1,986.86` | `2` (`0.0041%`) |
| **Consolidated Unique** | `40,575` | `0` | `1,248.5` | `3,427.0` | `3,290.65` | `4,952.0` | `7,280` | `1,984.77` | `2` (`0.0049%`) |

### 2.7 Forecasting-Window & Split Feasibility

Using `horizon = 1h` on the `40,575` eligible consolidated timestamps (requiring all `L` consecutive historical hours and target hour to be present):

| Window Length (`L`) | Eligible Targets | Valid Samples | Rejected Total | Rejected Due to Discontinuity |
| ---: | ---: | ---: | ---: | ---: |
| `12 hours` | `40,575` | `31,826` | `8,749` | `8,737` |
| `24 hours` | `40,575` | `28,871` | `11,704` | `11,681` |
| `48 hours` | `40,575` | `25,447` | `15,128` | `15,084` |
| `72 hours` | `40,575` | `23,000` | `17,575` | `17,509` |

Preliminary deterministic `60% / 20% / 20%` chronological partition boundaries on the `40,575` consolidated timestamps:

| Partition | Timestamps | Ratio | Date Range | Conservative `L=24` Windows | Cross-Boundary `L=24` Windows |
| :--- | ---: | ---: | :--- | ---: | ---: |
| **Train** | `24,345` | `0.60` | `2012-10-02T09:00` → `2016-11-20T05:00` | `13,620` | `13,620` |
| **Validation** | `8,115` | `0.20` | `2016-11-20T06:00` → `2017-10-26T17:00` | `7,541` | `7,565` |
| **Test** | `8,115` | `0.20` | `2017-10-26T18:00` → `2018-09-30T23:00` | `7,662` | `7,686` |

---

## 3. Comparison with External Published Reference Statistics

| Metric | External Reference | TrafficGuard Independent Audit | Explanation |
| :--- | ---: | ---: | :--- |
| Original rows | `48,204` | `48,204` | Exact match |
| Exact duplicates | `17` | `17` excess (`34` involved) | Exact match |
| Unique timestamps | `40,575` | `40,575` | Exact match |
| Valid `24h` forecasting sequences | `~28,855` | `28,871` | Difference of `16` sequences. Sensitivity check shows dropping the single `rain_1h=9831.3` row (`2016-07-11 17:00`) reduces valid `24h` sequences from `28,871` to `28,855` (and dropping `temp=0` further reduces to `28,797`). TrafficGuard retains valid `traffic_volume` observations when unused weather columns are anomalous, making `28,871` our authoritative count. |

---

## 4. Proposed D3 Preprocessing Decisions

1. **Preserve `"None"` in `holiday`:** Always load CSV with `keep_default_na=False` so non-holidays map cleanly to `is_holiday = 0`.
2. **Timestamp Consolidation:** Deduplicate repeated timestamps (`48,204 -> 40,575`) after verifying `traffic_volume` agreement (and excluding any future conflicting group if encountered).
3. **Retain Valid Traffic Despite Unused Weather Anomalies:** Because TrafficGuard's 7 standard features use `traffic_volume` plus calendar/cyclical encodings (`hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `is_weekend`, `is_holiday`), do **not** drop valid traffic records solely due to `temp=0.0` or `rain_1h=9831.3`.
4. **No Cross-Gap Imputation for Ground Truth:** Never backfill or interpolate across multi-hour missing gaps (`11,976` absent hours) as if they were real sensor readings; construct base forecasting windows exclusively from contiguous observed sequences.
5. **Conservative Within-Partition Splitting:** Adopt the `conservative_within_partition` 60/20/20 chronological split (`13,620` train / `7,541` val / `7,662` test `L=24` windows) so validation and test windows never overlap training timestamps, and fit all scalers strictly on the training partition.

---

## 5. Remaining Uncertainties

- **DST Local-Time Ambiguity:** `date_time` uses naive local US Central Time (`America/Chicago`). Audit detected `58` repeated early-morning November timestamps (`00:00–02:00`, including DST fall-back `2012-11-04 01:00:00`) and `19` March `01:00 -> 03:00` 2-hour jumps (including DST spring-forward dates `2014-03-09` and `2017-03-12`). Timestamps are kept in local time without silent UTC conversion.
- **Root Cause of Absent Hours & Zero-Traffic Events:** Absent timestamps (especially the `7,386`-hour gap in `2014–2015`) and the `2` zero-traffic rows on `2016-07-23` cannot be definitively labeled as sensor hardware failures versus upstream logging omissions or road closures from the CSV alone.
