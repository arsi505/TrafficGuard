# TrafficGuard

**TrafficGuard: Missingness- and Staleness-Aware Deep Learning for Robust Traffic Flow Forecasting Under Temporal Sensor Outages**

A reproducible undergraduate deep learning research platform comparing `1D-CNN`, `LSTM`, and `CNN-LSTM` traffic forecasting models alongside conventional baselines under controlled missing historical observations.

---

## A. Project Introduction

Roadside traffic loop detectors frequently suffer transient telemetry dropouts and sustained sensor outages. Forecasting models trained solely on complete historical windows degrade sharply when consecutive observations immediately preceding prediction go missing.

**TrafficGuard** systematically studies next-hour (`t`) traffic flow forecasting from a `24`-hour historical window (`t-24 .. t-1`) under controlled temporal sensor outages (`3`–`12` missing hours across `early`, `middle`, `recent`, `random`, and unseen held-out `two_burst` patterns). It isolates the incremental value of **mixed-outage training (`V2`)**, explicit binary **observation masks (`V3`)**, and normalized **staleness-aware features (`V4`)** over standard clean-data training (`V1`).

> **Scope Note:** TrafficGuard is an undergraduate deep learning research project evaluated on historical single-station records; it is not a peer-reviewed publication, live sensor monitor, or commercial deployment.

---

## B. Application Preview

| Research Overview | Live Forecasting Lab |
| :---: | :---: |
| ![Research Overview](docs/screenshots/01_research_overview.png) | ![Forecasting Lab](docs/screenshots/03_forecasting_lab.png) |
| **Robustness Simulator (`recent_k12`)** | **Model Comparison (21 Scenarios)** |
| ![Robustness Simulator](docs/screenshots/10_recent_outage_demonstration.png) | ![Model Comparison](docs/screenshots/05_model_comparison.png) |

---

## C. Main Features

- **Three Deep Learning Architectures (`src/trafficguard/models/`):** `1D-CNN` (`56,129`–`56,321` params), `LSTM` (`20,801`–`21,313` params), and hybrid `CNN-LSTM` (`27,905`–`28,097` params) sharing a unified `TrafficForecastModel` contract.
- **Controlled Outage & Causal Reliability Pipeline (`src/trafficguard/robustness/`):** Deterministic `SHA-256`/`PCG64` outage masks, causal forward-fill imputation with training-only weekday/hour fallback, binary observation masks, and elapsed staleness features.
- **Conventional Baselines:** Mask-aware `Persistence`, outage-invariant `Seasonal Average`, `XGBoost-Standard (V1)`, and `XGBoost-Robust (V4)`.
- **Interactive 8-Page Streamlit Research Application (`dashboard/`):** Live CPU/CUDA checkpoint inference, interactive outage simulation (`Reproduce D7` vs `Interactive` modes), dataset gap explorer, model comparison, ablation/error analytics, and CSV/JSON exports.
- **Independent Verification & Integrity Locks:** Cryptographic dataset/protocol fingerprints, 19-point integrity audit, and 128 automated tests.

---

## D. System Architecture

```mermaid
flowchart LR
    A["UCI Dataset (ID 492)"] --> B["Leakage-Safe Preprocessing (D3)"]
    B --> C["Outage Simulation (D4)"]
    C --> D["Reliability Features (V1-V4)"]
    D --> E["Neural Models & Baselines (D5-D6)"]
    E --> F["21-Scenario Test Evaluation (D7: 924 Runs)"]
    F --> G["8-Page Streamlit Research App (D8)"]
```

---

## E. Dataset

- **Source:** [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B) (UCI Machine Learning Repository, ID `492`, `CC BY 4.0`, John Hogue, 2019).
- **Monitoring Scope:** Single westbound I-94 traffic detector between Minneapolis and St. Paul (`2012-10-02` to `2018-09-30`).
- **Counts & Splits:** `48,204` raw records → `40,575` consolidated unique hourly observations (`2,589` continuous segments) → **`28,823` forecasting windows** (`24h` input → `1h` target) split chronologically (`60% / 20% / 20%`): **`13,620` train / `7,541` validation / `7,662` test** samples.

---

## F. Experimental Methodology

- **Matrix:** `3` neural architectures × `4` versions (`V1–V4`) × `3` seeds (`[42, 123, 2026]`) = **`36` neural runs**, plus **`6` XGBoost models** (`3` standard + `3` robust) and **`2` non-learning baselines** (`Persistence`, `Seasonal Average`).
- **Evaluation Scenarios (`21`):** `17` primary conditions (`clean` + `{random, early, middle, recent}` × `{3, 6, 9, 12}`h) + `4` unseen held-out conditions (`two_burst` × `{3, 6, 9, 12}`h).
- **Total Evaluations:** `44 × 21 = 924` run-scenario evaluations (`7,079,688` logical test predictions across `7,662` frozen test samples).

| Version | Features (`24 × F`) | Training Regime | Reliability Signals |
| :--- | :---: | :--- | :--- |
| **`V1`** | `7` | Clean windows only | None (standard traffic + cyclical/holiday features) |
| **`V2`** | `7` | Mixed outages (`20%` clean / `80%` primary) | Causal forward-fill + training seasonal fallback |
| **`V3`** | `8` | Mixed outages (`20%` clean / `80%` primary) | `V2` + explicit binary `observation_mask` |
| **`V4`** | `9` | Mixed outages (`20%` clean / `80%` primary) | `V3` + sequence-normalized `staleness` |

---

## G. Main Research Results (`Mean ± SD` across 3 seeds, Vehicles/Hour)

- **Best Overall Model (`All 21 Scenarios`):** **`1D-CNN V3`** (which was also the pre-test validation winner at `190.18 ± 2.76` `validation_mixed_mae`) achieved **`195.48 ± 6.75` MAE** (`168.11 ± 8.02` clean, `195.23 ± 5.41` primary outages, `203.33 ± 12.66` held-out `two_burst`).
- **Best Clean-Condition Baseline:** **`XGBoost-Standard V1`** achieved **`151.11 ± 0.00` MAE** on clean windows but degraded to `596.32` on primary outages (`2,051.58` on `recent_k12`).
- **Best Held-Out Neural Model:** **`LSTM V4`** achieved **`201.33 ± 4.26` MAE** on unseen `two_burst` outages (`200.88 ± 3.79` overall).
- **Best Held-Out Method Overall:** **`XGBoost-Robust V4`** achieved **`193.96 ± 2.60` MAE** on unseen `two_burst` (`199.70 ± 2.05` overall).
- **Ablation Findings:** Mixed-outage training (`V1→V2`) and observation masks (`V2→V3`) improved all `3` neural architectures across `3/3` seeds (`-57.8%` to `-62.8%` total `V1→V4` overall MAE reduction). Adding `staleness` (`V3→V4`) improved `LSTM` (`-3.23` MAE primary outages, `-6.35` held-out) while slightly increasing primary-outage MAE on `1D-CNN` (`+11.29`) and `CNN-LSTM` (`+6.65`). `CNN-LSTM` was not the overall winning architecture.

See [docs/research_results.md](docs/research_results.md) for full tables and error decomposition.

---

## H. Quick Start (Pathway A — Pretrained Application, CPU Compatible)

Tested on **Windows 11 Pro (PowerShell, Python 3.11.9)**. GPU is optional; interactive inference defaults to CPU.

```powershell
# 0. Clone the repository
git clone https://github.com/arsi505/TrafficGuard.git
cd TrafficGuard

# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv

# 2. Install CPU PyTorch (or install CUDA 11.8 wheel per docs/reproducibility_guide.md)
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\pip.exe install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e . --no-build-isolation --no-deps

# 3. Restore pretrained release artifacts directly from GitHub Release v1.0.0 (verifies SHA-256)
.\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --url https://github.com/arsi505/TrafficGuard/releases/download/v1.0.0/trafficguard-pretrained-v1.0.0.zip
# Or restore from a locally downloaded archive:
# .\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --archive dist\trafficguard-pretrained-v1.0.0.zip

# 4. Launch the interactive Streamlit application (or run .\run_trafficguard.bat)
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8504 --server.headless true
```

---

## I. Full Research Reproduction (Pathway B)

```powershell
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\audit_dataset.py
.\.venv\Scripts\python.exe scripts\prepare_dataset.py
.\.venv\Scripts\python.exe scripts\verify_robustness.py
.\.venv\Scripts\python.exe scripts\verify_models.py
.\.venv\Scripts\python.exe scripts\run_experiments.py --lock-only
.\.venv\Scripts\python.exe scripts\run_experiments.py --device cuda:0
.\.venv\Scripts\python.exe scripts\evaluate_experiments.py --device cuda:0
.\.venv\Scripts\python.exe scripts\analyze_results.py
.\.venv\Scripts\python.exe scripts\generate_research_figures.py
.\.venv\Scripts\python.exe scripts\verify_experiments.py
```

---

## J. Quality Assurance

- **Automated Tests:** `131` passing tests (`pytest`, including unit, data-leakage, model, training, D7 pipeline, Streamlit AppTest, and D9/D10 regression suites).
- **Scientific Audits:** `19/19` integrity checks (`scripts/verify_experiments.py`), `294/294` immutable artifact SHA-256 matches, `924/924` zero-discrepancy independent metric recalculations (`d9_scientific_audit.json`), and `876/876` archived prediction equivalence checks (`max_abs_discrepancy = 0.000977` v/h).
- **Code Quality:** `ruff check .`, `ruff format --check .`, and `pip check` pass cleanly.

---

## K. Repository Organization

```text
TrafficGuard/
├── .github/workflows/ci.yml   # Lightweight CPU CI (ruff + unit tests)
├── configs/default.yaml       # Centralized configuration
├── src/trafficguard/          # Core data, robustness, models, training, evaluation package
├── dashboard/                 # 8-page Streamlit application (pages/, services/, components/)
├── scripts/                   # Acquisition, preprocessing, training, evaluation, QA & restore CLIs
├── tests/                     # Unit, causal-leakage, integration, AppTest & regression tests
├── releases/                  # artifact_manifest.json (release package SHA-256 registry)
├── results/metrics/           # Tracked CSV/JSON metrics, findings, locks, and audits
├── experiments/               # Presentation evidence packages (arslan/, faraz/, faria/)
├── docs/                      # Methodology, QA reports, user guide & 11 screenshots
├── run_trafficguard.bat       # Windows localhost launcher (probes ports 8501..8599)
├── CITATION.cff               # Academic citation metadata
└── CHANGELOG.md               # Release notes (v1.0.0)
```

---

## L. Limitations

- **Single Monitoring Station:** Models are trained and evaluated on one westbound I-94 detector, not a multi-sensor spatial network.
- **Historical Replay & Simulated Outages:** Outages (`3–12h`) are synthetically masked over historical data rather than representing confirmed physical detector failures.
- **Three-Seed Variability & Unmatched Capacities:** Results reflect 3 random seeds (`ddof=1`) and practical baseline capacities (`~21k`–`56k` parameters) rather than parameter-matched sweeps.
- **Fixed vs. Refreshed Augmentation:** `XGBoost-Robust` fits once on `epoch=0` static corruption, whereas neural models refresh mixed outages every epoch.
- **Dataset & Calendar Quirks:** Nominal gaps (`22.79%`) are unrecorded intervals; US Central Time includes DST transitions; holiday markers appear only at `00:00`.
- **Architecture-Dependent Staleness & Security Scope:** Normalized staleness (`V4`) improved `LSTM` but did not improve `1D-CNN` or `CNN-LSTM` over `V3`; offline dependency vulnerability database scanning was not performed.

---

## M. Learning TrafficGuard

TrafficGuard includes a structured academic learning hub for both newcomers and the three presentation participants:

- **Start Here:** [Shared Academic Learning Hub](docs/learning/README.md) · [Shared Deep Learning & Time-Series Fundamentals](docs/learning/shared_fundamentals.md) · [Presentation Structure (~42 min)](docs/learning/presentation_structure.md)
- **Arslan (CNN-LSTM & Forecasting Reliability):** [Study Guide](experiments/arslan/STUDY_GUIDE.md) · [Study-File Index](experiments/arslan/STUDY_FILE_INDEX.md) · [ChatGPT Study Prompt](experiments/arslan/CHATGPT_STUDY_PROMPT.md)
- **Faraz (LSTM & Held-Out Outage Generalization):** [Study Guide](experiments/faraz/STUDY_GUIDE.md) · [Study-File Index](experiments/faraz/STUDY_FILE_INDEX.md) · [ChatGPT Study Prompt](experiments/faraz/CHATGPT_STUDY_PROMPT.md)
- **Faria (1D-CNN & Computational Efficiency):** [Study Guide](experiments/faria/STUDY_GUIDE.md) · [Study-File Index](experiments/faria/STUDY_FILE_INDEX.md) · [ChatGPT Study Prompt](experiments/faria/CHATGPT_STUDY_PROMPT.md)

---

## N. Citation, Licensing & Attribution

- **Source-Code License (`MIT`):** Original TrafficGuard source code, scripts, and documentation are licensed under the [MIT License](LICENSE) (Copyright © 2026 Muhammad Arslan).
- **Dataset Attribution (`CC BY 4.0`):** Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5X60B>. Derived/prepared datasets in the release archive remain subject to `CC BY 4.0` attribution.
- **Project Citation:** See [CITATION.cff](CITATION.cff).
- **Presentation Sections (Unified Codebase):** **Arslan** (`CNN-LSTM` hybrid, outage simulation & full technical implementation), **Faraz** (`LSTM` & unseen `two_burst` generalization), **Faria** (`1D-CNN` & computational efficiency).
