# TrafficGuard Phase D8 Visual Acceptance Report

**Date:** `2026-12-06`  
**Server Endpoint:** `http://127.0.0.1:8504` (after resolving `WinError 10048` on ports `8501` and `8502`)  
**Browser Environment:** Isolated Antigravity Chromium browser (personal Chrome/Edge profiles untouched)  
**Viewports Tested:** Desktop `1920 × 1080` and Laptop `1366 × 768`

---

## 1. Port-Binding Diagnosis & Resolution

- **Observed Symptom:** `streamlit run` on `127.0.0.1:8501` exited with `Port 8501 is not available`.
- **Root Cause:** Python `socket.bind(("127.0.0.1", p))` raised `WinError 10048` (`WSAEADDRINUSE`) on ports `8501` and `8502`, whereas `8503`, `8504`, and `8510` bound cleanly. The previous `run_trafficguard.bat` checked `Get-NetTCPConnection -State Listen`, which missed non-listening bound/reserved sockets on `8501`/`8502`.
- **Resolution:** Updated `run_trafficguard.bat` to probe ports sequentially (`8501..8599`) using an actual Python `socket.bind(('127.0.0.1', p))` test and launch Streamlit headless on `127.0.0.1` without opening any personal browser.

---

## 2. Page-by-Page Visual & Interactive Acceptance Matrix

| # | Page | `1920×1080` | `1366×768` | Interactive Checks Verified | Status |
| :-: | :--- | :---: | :---: | :--- | :--- |
| 1 | **Research Overview** (`/`) | Pass | Pass | Verified KPI cards (`48,204`, `40,575`, `28,823`, `36/36`, `21`, `924`, `195.48 v/h` `1D-CNN V3`, `19/19 Passed`), baseline chart, and V1→V4 ablation chart/table. | **PASSED** |
| 2 | **Dataset Explorer** (`/dataset`) | Pass | Pass | Filtered chronological partition (`All` → `test`, `8,115` rows), inspected gap-preserving timeline (`connectgaps=False`), diurnal/weekday/heatmap charts, and temporal gap tables. | **PASSED** |
| 3 | **Forecasting Lab** (`/forecasting`) | Pass | Pass | Verified default validation winner (`1D-CNN V3 seed 2026`), switched to `LSTM V4 seed 42`, confirmed live prediction (`6300.8 v/h`), error, measured latency, and checkpoint metadata. | **PASSED** |
| 4 | **Robustness Simulator** (`/simulator`) | Pass | Pass | Tested `recent_k6`, `recent_k12` + `Reveal hidden original traffic`, held-out `two_burst_k12`, and `Interactive Simulation` mode; confirmed broken gap lines, mask bar, staleness trace, and archived D7 match (`0.0000 v/h` diff). | **PASSED** |
| 5 | **Model Comparison** (`/comparison`) | Pass | Pass | Switched condition scope (`Clean Only`) and metric (`RMSE`), verified updated bar chart (`XGBoost-Standard V1` lowest clean RMSE, `1D-CNN V3` second), heatmap, and tables. | **PASSED** |
| 6 | **Research Analytics** (`/analytics`) | Pass | Pass | Inspected all 6 tabs (`A` Ablation, `B` Placement, `C` Severity, `D` Held-Out `LSTM V4` vs `XGBoost-Robust`, `E` Error Analysis, `F` D7 Training Histories). | **PASSED** |
| 7 | **Architecture Explorer** (`/architectures`) | Pass | Pass | Inspected `1D-CNN (Faria)`, `LSTM (Faraz)`, and `CNN-LSTM (Arslan)` tabs, D5 diagrams, and switched version `V4` → `V1` verifying parameter count updates. | **PASSED** |
| 8 | **System Information** (`/system`) | Pass | Pass | Verified Python `3.11.9`, PyTorch `2.7.1+cu118`, `cpu` default (`GTX 1650` detected), `19/19` integrity, fingerprints, `36/36` checkpoints, `44/44` prediction archives, and PowerShell CLI guide. | **PASSED** |

---

## 3. Defects Found & Fixed During Visual Inspection

1. **KPI Card Mid-Number Wrapping at `1366×768` (`theme.py`):** Added `white-space: nowrap` and responsive `clamp(1.05rem, 1.35vw, 1.38rem)` sizing on `.tg-kpi-value` plus uniform flex `min-height: 108px`.
2. **Duplicate `"XGBoost-Robust (V4) (V4)"` Label (`config.py`):** Removed `(V4)`/`(V1)` suffix from `ARCH_DISPLAY_NAMES` so display labels render cleanly once.
3. **Page 1 Ablation Table Cropping at `1366×768` (`01_research_overview.py`):** Stacked the ablation chart and table full-width instead of a cramped 2-column split.
4. **Page 4 Outage Line Bridging Missing Hours (`charts.py`):** Changed `Available Observations (Mask=1)` to plot `np.nan` at `mask == 0` with `connectgaps=False` so missing intervals visibly break the observed trace.
5. **Page 5 Filter Tag Squishing & X-Label Clipping (`05_model_comparison.py`, `charts.py`):** Split the 4-column filter row into two 2-column rows and increased bar-chart bottom margin (`b=95`, `height=450`).
6. **Page 7 Tab Overflow (`07_architecture_explorer.py`):** Shortened tab titles (`1D-CNN (Faria)`, `LSTM (Faraz)`, `CNN-LSTM (Arslan)`) so all 3 tabs fit without scroll arrows at `1366×768`.

---

## 4. Captured Verification Screenshots (`docs/screenshots/`)

- `01_research_overview.png` — Page 1 Research Overview (`1920×1080`, post-fix)
- `02_dataset_explorer.png` — Page 2 Dataset Explorer (`test` partition active)
- `03_forecasting_lab.png` — Page 3 Forecasting Lab (default validation winner `1D-CNN V3 seed 2026`)
- `04_robustness_simulator.png` — Page 4 Robustness Simulator (initial state)
- `05_model_comparison.png` — Page 5 Model Comparison (`1920×1080`, post-fix)
- `06_research_analytics.png` — Page 6 Research Analytics (Tab A Ablation)
- `07_architecture_explorer.png` — Page 7 Architecture Explorer (`1920×1080`, post-fix)
- `08_system_information.png` — Page 8 System Information (`19/19` integrity)
- `09_live_forecasting_demonstration.png` — Live inference demonstration (`LSTM V4 seed 42`)
- `10_recent_outage_demonstration.png` — `recent_k12` outage with broken gap trace & retrospective hidden ground truth (`post-fix`)
- `11_held_out_two_burst_demonstration.png` — Held-out `two_burst_k12` outage with disjoint observed segments (`post-fix`)
