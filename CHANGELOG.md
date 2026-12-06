# Changelog

All notable milestones for **TrafficGuard** are documented in this file.

## [v1.0.0] — Initial Release Preparation (2026-12-06)

### Added
- **Data Acquisition & Preprocessing (`D2`–`D3`):** Official UCI Metro Interstate Traffic Volume (`ID 492`) audit (`48,204` raw rows → `40,575` unique hourly observations → `28,823` contiguous `24h→1h` windows), training-only Z-score standardization, and weekday/hour fallback profiles.
- **Outage Simulation & Reliability Features (`D4`):** Deterministic `SHA-256`/`PCG64` outage masks across `21` scenarios (`17` primary + `4` held-out `two_burst`), causal forward-fill imputation, observation masks (`V3`), and normalized staleness (`V4`).
- **Forecasting Models & Training Infrastructure (`D5`–`D6`):** `TrafficCNN`, `TrafficLSTM`, and `TrafficCNNLSTM` architectures, resumable training engine, shared validation protocol, `Persistence`, `Seasonal Average`, and `XGBoost` (`V1`/`V4`) baselines.
- **Experimental Evaluation (`D7`):** `36` neural runs + `8` baseline definitions evaluated across `21` scenarios (`924` evaluations, `7,079,688` predictions) with `1D-CNN V3` achieving `195.48 ± 6.75` overall MAE and `LSTM V4` leading neural held-out generalization (`201.33 ± 4.26`).
- **Interactive Streamlit Research Application (`D8`):** Eight-page dark-navy dashboard with live checkpoint inference, outage simulation, model comparison, research analytics, architecture explorer, exports, and visual acceptance across `1920×1080` and `1366×768`.
- **Quality Assurance & Release Packaging (`D9`–`D10`):** Independent audit (`924/924` metric recalculation, `876/876` prediction equivalence, `128` pytest tests), `dist/trafficguard-pretrained-v1.0.0.zip` (`31.16 MB`), `releases/artifact_manifest.json`, `scripts/restore_release_artifacts.py`, and lightweight GitHub Actions CI.
