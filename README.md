# TrafficGuard

## Interactive research dashboard (D8)

Launch locally with `run_trafficguard.bat` or `./.venv/Scripts/python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501` in PowerShell. The eight-page app reads the frozen D7 evidence and performs real production-checkpoint inference. See [dashboard user guide](docs/dashboard_user_guide.md), [architecture](docs/dashboard_architecture.md), and [presentation demo guide](docs/presentation_demo_guide.md).

**TrafficGuard: Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow Forecasting Under Temporal Sensor Outages**

---

## 1. Project Overview

TrafficGuard is an undergraduate Deep Learning research project developed as one integrated software system (`src/trafficguard/`, unified experiment pipeline, evaluation framework, and interactive Streamlit dashboard) covering three interconnected research components:

- **Arslan:** CNN-LSTM hybrid architecture, temporal sensor outage simulation, and robustness evaluation. *(Currently responsible for complete technical development.)*
- **Faraz:** LSTM architecture, sequential learning, and unseen-outage generalization.
- **Faria:** 1D-CNN architecture, convolutional learning, and computational efficiency.

---

## 2. Research Problem & Proposed Questions

Real-world intelligent transportation systems depend on roadside loop detectors and traffic sensors that frequently experience temporary telemetry dropouts, delayed packets, or sustained outages. Standard time-series forecasters trained on clean historical windows often degrade sharply when consecutive recent or mid-window observations are missing.

### Proposed Research Questions

1. How severely do controlled missing observations—and specifically **early**, **middle**, and **recent** temporal sensor outages of 3–12 hours—degrade next-hour traffic flow forecasting across `1D-CNN`, `LSTM`, and `CNN-LSTM` models?
2. To what extent does **mixed-outage training** (`V2`) improve robustness compared with standard clean-data training (`V1`)?
3. Do explicit **observation masks** (`V3`) and **staleness-aware features** (`V4`) provide measurable accuracy and robustness gains under both seen and unseen outage durations/patterns?
4. What are the accuracy-vs.-efficiency trade-offs (MAE, RMSE, relative robustness degradation, parameter count, and inference latency) across the three architectures?

---

## 3. Planned Neural Architectures & Variants

*(Planned contracts documented in [docs/technical_specification.md](docs/technical_specification.md); not yet implemented in Phase D1.)*

- **Architectures:** `1D-CNN`, `LSTM`, and `CNN-LSTM`
- **Input Tensor Contract:** `(Batch size, Sequence length, Feature count)` with provisional `sequence_length = 24` and single-step regression output `(Batch size, 1)`
- **Model Variants:**
  - `V1`: Clean-data training with 7 standard historical features (`traffic_volume`, `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `is_weekend`, `is_holiday`)
  - `V2`: Mixed-outage training with the 7 standard features
  - `V3`: Mixed-outage training with 8 features (`+ observation_mask`)
  - `V4`: Mixed-outage training with 9 features (`+ observation_mask`, `+ staleness`)
- **Dataset (Target for Phase D2):** Metro Interstate Traffic Volume (UCI Machine Learning Repository, ID `492`, CC BY 4.0)

---

## 4. Environment Setup Instructions

### Prerequisites

- Windows 10/11 (64-bit)
- Python `3.11` (verified with Python `3.11.9`)
- Git

### Virtual Environment & Dependency Installation

```powershell
# 1. Create isolated virtual environment with Python 3.11
py -3.11 -m venv .venv

# 2. Upgrade packaging tools inside .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

# 3. Install PyTorch (CUDA 11.8 build for NVIDIA GPUs with Driver >= 452.39)
.\.venv\Scripts\pip.exe install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Alternative CPU-only PyTorch build (if no compatible NVIDIA GPU/driver is present):
# .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install runtime + development dependencies and editable TrafficGuard package
.\.venv\Scripts\pip.exe install -r requirements-dev.txt
.\.venv\Scripts\pip.exe install -e . --no-build-isolation --no-deps
```

For exact pinned environment reproduction, see `requirements-lock.txt`.

---

## 5. Project Directory Structure

```text
TrafficGuard/
├── .venv/                  # Isolated Python 3.11 virtual environment (gitignored)
├── configs/                # Central YAML configuration (configs/default.yaml)
├── data/                   # raw/, interim/, processed/ (large data files gitignored)
├── src/trafficguard/       # Core installable package
│   ├── data/
│   ├── models/
│   ├── robustness/
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── scripts/                # CLI utilities (e.g., verify_environment.py)
├── experiments/            # arslan/, faraz/, faria/
├── checkpoints/            # Saved model weights (gitignored)
├── results/                # metrics/, figures/, predictions/, benchmarks/
├── dashboard/              # pages/, components/, assets/
├── notebooks/              # Exploratory notebooks
├── tests/                  # unit/, integration/, test_environment.py
├── logs/                   # Runtime & verification logs (gitignored)
├── docs/                   # environment_report.md, technical_specification.md, development_progress.md
├── reports/                # arslan/, faraz/, faria/
└── presentations/          # Academic slides
```

---

## 6. Running Environment Verification & Quality Checks

Always invoke commands using the `.venv` Python executable:

```powershell
# Environment verification script (writes logs/environment_verification.json)
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Dependency compatibility check
.\.venv\Scripts\pip.exe check

# Automated smoke tests
.\.venv\Scripts\python.exe -m pytest

# Linting and formatting checks
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

---

## 7. Development Phase Roadmap & Current Status

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **D1** | Environment and infrastructure | Completed |
| **D2** | Dataset acquisition and audit | Completed |
| **D3** | Data preprocessing | Completed |
| **D4** | Outage simulation and reliability features | Completed |
| **D5** | Neural network architectures | Completed |
| **D6** | Training infrastructure | Completed |
| **D7** | Research experiments and evaluation | Completed |
| **D8** | Interactive dashboard | Partially verified; browser visual check pending |
| **D9** | Testing and quality assurance | Pending |
| **D10** | Documentation and GitHub publication | Pending |

### Dataset Attribution & D2 Summary

> Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B. (`CC BY 4.0`)

- **Acquisition & Verification:** Official UCI archive acquired into `data/raw/` (`48,204` raw rows, `40,575` consolidated unique hourly timestamps, `28,871` contiguous `24h + 1h` samples; conservative 60/20/20 split yields `13,620` train / `7,541` val / `7,662` test samples).
- **D3 Preprocessing Pipeline:** Executed via `scripts/prepare_dataset.py`, producing `data/interim/traffic_cleaned.csv`, training-only `data/processed/scaler.json` (`mean=3262.32`, `std=1991.16`), `data/processed/historical_profiles.json`, pickle-free NPZ sequence archives (`train.npz`, `validation.npz`, `test.npz`), and `TrafficGuardWindowDataset`.
- **D4 Robustness Infrastructure:** Implemented in `src/trafficguard/robustness/` and verified via `scripts/verify_robustness.py` (`21` registered scenarios: `17` principal + `4` held-out `two_burst`; causal forward-fill + training-only seasonal fallback; `V1–V4` feature schemas; deterministic `TrafficGuardRobustDataset`).
- **D5 Neural Architectures:** Implemented `TrafficCNN` (Faria), `TrafficLSTM` (Faraz), and `TrafficCNNLSTM` (Arslan) in `src/trafficguard/models/` with centralized factory `build_model(architecture, version, config)`, analytical parameter verification (`56,129`–`56,321` / `20,801`–`21,313` / `27,905`–`28,097`), and CPU/CUDA benchmarks.
- **D6 Training & Baseline Infrastructure:** Implemented resumable `train_single_experiment`, `SharedValidationProtocol`, `EarlyStopping`, atomic `weights_only=True` checkpointing, `PersistenceBaseline`, `SeasonalAverageBaseline`, `XGBoostTrafficBaseline`, and the 36-run + 8-baseline `experiment_registry.json` planner.
- **D7 Scientific Experiments & Evaluation:** Executed all 36 neural runs + 8 baselines across all 21 test scenarios (`924` evaluations, `7,079,688` predictions). Pre-test validation winner `1D-CNN V3` achieved the best overall 21-scenario MAE (`195.48 ± 6.75` vehicles/hour), `LSTM V4` led all neural models on unseen `two_burst` (`201.33 ± 4.26`), and reliability-aware training (`V2–V4`) reduced primary-outage errors by `57.8%–65.4%` vs `V1`.
- **Pipeline Scripts:** `scripts/download_dataset.py`, `scripts/audit_dataset.py`, `scripts/explore_dataset.py`, `scripts/prepare_dataset.py`, `scripts/verify_robustness.py`, `scripts/verify_models.py`, `scripts/benchmark_models.py`, `scripts/train_model.py`, `scripts/train_baselines.py`, `scripts/plan_experiments.py`, `scripts/verify_training.py`, `scripts/run_experiments.py`, `scripts/evaluate_experiments.py`, `scripts/analyze_results.py`, `scripts/generate_research_figures.py`, `scripts/verify_experiments.py`.

See [docs/development_progress.md](docs/development_progress.md), [docs/environment_report.md](docs/environment_report.md), [docs/dataset_audit.md](docs/dataset_audit.md), [docs/data_preprocessing.md](docs/data_preprocessing.md), [docs/robustness_methodology.md](docs/robustness_methodology.md), [docs/model_architectures.md](docs/model_architectures.md), [docs/training_methodology.md](docs/training_methodology.md), [docs/experiment_protocol.md](docs/experiment_protocol.md), [docs/research_results.md](docs/research_results.md), and [docs/dashboard_integration_contract.md](docs/dashboard_integration_contract.md) for full details.
