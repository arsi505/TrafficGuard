# AGENTS.md — Persistent Development Instructions for TrafficGuard

## 1. Project Context

- **Project Name:** TrafficGuard
- **Full Academic Title:** *TrafficGuard: Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow Forecasting Under Temporal Sensor Outages*
- **Workspace Root:** `D:\TrafficGuard` (Windows)
- **Context:** Undergraduate Deep Learning final project with three interconnected research components:
  - **Arslan:** CNN-LSTM hybrid architecture, sensor outage simulation, and robustness evaluation.
  - **Faraz:** LSTM architecture, sequential learning, and unseen-outage generalization.
  - **Faria:** 1D-CNN architecture, convolutional learning, and computational efficiency.
- **Implementation Model:** Developed as one integrated application with a shared dataset pipeline, training infrastructure, evaluation framework, and interactive research dashboard. Arslan is currently responsible for complete technical development; do not fabricate individual contributions, authorship, or Git history.
- **Timeline:** Four intensive development days. Prioritize reliability, implementation efficiency, academic correctness, and maintainability. Avoid unnecessary enterprise-level complexity.

---

## 2. Research Objectives

1. Predict next-hour traffic volume using historical traffic measurements.
2. Compare 1D-CNN, LSTM, and CNN-LSTM architectures.
3. Simulate controlled missing traffic observations.
4. Investigate early, middle, and recent sensor outages.
5. Implement observation masks and staleness-aware features.
6. Compare standard and robustness-aware training.
7. Evaluate model generalization under unseen outage patterns.
8. Measure forecasting accuracy and computational efficiency.
9. Provide an interactive research dashboard.
10. Support reproducible experiments and academic reporting.

---

## 3. Architecture & Development Roadmap

### Repository Layout

- `configs/` — Central YAML configuration (`configs/default.yaml`).
- `data/` — `raw/`, `interim/`, `processed/` (raw/large datasets gitignored).
- `src/trafficguard/` — Core installable package (`data/`, `models/`, `robustness/`, `training/`, `evaluation/`, `utils/`).
- `scripts/` — CLI utilities (e.g., `verify_environment.py`).
- `experiments/` — Per-researcher experiment configs/notes (`arslan/`, `faraz/`, `faria/`).
- `checkpoints/` — Saved model weights (gitignored).
- `results/` — `metrics/`, `figures/`, `predictions/`, `benchmarks/`.
- `dashboard/` — Interactive Streamlit research app (`pages/`, `components/`, `assets/`).
- `notebooks/` — Exploratory/analysis notebooks.
- `tests/` — Automated tests (`unit/`, `integration/`, `test_environment.py`).
- `docs/` — Technical specifications, environment reports, and progress tracking.
- `reports/` & `presentations/` — Academic deliverables.

### Development Phases

- **D1:** Environment and infrastructure *(Completed)*
- **D2:** Dataset acquisition and audit *(Completed)*
- **D3:** Data preprocessing *(Completed)*
- **D4:** Outage simulation and reliability features *(Completed)*
- **D5:** Neural network architectures *(Completed)*
- **D6:** Training infrastructure *(Completed)*
- **D7:** Research experiments and evaluation *(Completed)*
  - **D8:** Interactive dashboard *(Completed — visual acceptance verified; see `docs/d8_visual_acceptance.md`)*
- **D9:** Testing and quality assurance *(Completed — independent QA & release readiness verified; see `docs/quality_assurance_report.md`)*
- **D10:** Documentation and GitHub publication *(Local release & packaging complete; remote GitHub publication pending authorization/auth — see `docs/release_readiness.md`)*

---

## 4. Coding & Engineering Standards

- **Virtual Environment:** Always use `D:\TrafficGuard\.venv\Scripts\python.exe` for Python, pip, pytest, and ruff commands.
- **Modularity & Reuse:** Keep modules single-purpose. Never duplicate training, evaluation, or outage-simulation logic.
- **Typing & Documentation:** Provide type hints on public/important interfaces and clear docstrings.
- **Paths:** Use `pathlib.Path` resolving relative to the project root where practical. Never hardcode machine-specific absolute paths in source code.
- **Configuration:** Drive hyperparameters, paths, and device selection (`auto | cpu | cuda`) through centralized YAML configuration (`configs/default.yaml`), not magic constants.
- **Error Handling & Logging:** Raise meaningful exceptions and use structured logging rather than silent failures.
- **Security:** Never embed credentials, tokens, or secrets in source code.
- **Code Quality Tools:** Format and lint with `ruff` (`ruff check .` and `ruff format --check .`) and test with `pytest`.

---

## 5. Mandatory Scientific Integrity Rules

Every developer and AI agent working on TrafficGuard MUST adhere strictly to the following rules:

1. **Never fabricate experimental results.**
2. **Never fabricate training metrics.**
3. **Never represent synthetic data as real observations.**
4. **Never fabricate academic references.**
5. **Never claim research novelty without supporting evidence.**
6. **Never modify test data to obtain better results.**
7. **Never allow future observations to leak into historical inputs.**
8. **Fit normalization and historical statistics using training data only.**
9. **Never tune model hyperparameters using final test targets.**
10. **Preserve genuine experimental evidence.**
11. **Clearly distinguish actual implementation from proposed features.**
12. **Accurately document individual contributions.**

---

## 6. Dataset Handling & Reproducibility Rules

- **Dataset:** Metro Interstate Traffic Volume (UCI ID 492, CC BY 4.0).
- **Splitting:** Chronological split (`0.60` train / `0.20` val / `0.20` test). Never shuffle across time before splitting.
- **Scaling:** Fit scalers only on the training split. Train on normalized targets; inverse-transform predictions to vehicles-per-hour for final evaluation (`MAE`, `RMSE`).
- **Seeds & Determinism:** Set and record random seeds (`42`, `123`, `2026` in `configs/default.yaml`) across Python, NumPy, and PyTorch.
- **Hardware Portability:** Support both CPU and CUDA via configurable device selection (`auto` resolves to CUDA when usable, otherwise CPU).

---

## 7. Instructions for Future Development Agents

1. **Inspect First:** Always inspect existing project files (`configs/default.yaml`, `docs/technical_specification.md`, `docs/development_progress.md`, and relevant `src/trafficguard/` modules) before making edits.
2. **Stay Within Phase Scope:** Respect phase boundaries and shared contracts in `docs/technical_specification.md`.
3. **Verify Before Declaring Done:** Before marking any task or phase complete, execute the relevant `pytest` suite, `ruff check`, `ruff format --check`, and verification scripts using `D:\TrafficGuard\.venv\Scripts\python.exe`, and report only directly observed results.
