# TrafficGuard Phase D10 Release-Readiness Inventory

**Generated:** `2026-12-06`  
**Inventory Data:** `results/metrics/d9_release_readiness.json`

---

## 1. Tracked GitHub Repository Scope (`224` Files, `3.682 MB`)

Directly tracked in Git (`git ls-files`):
- **Core Package (`src/trafficguard/`):** `data/`, `robustness/`, `models/`, `training/`, `evaluation/`, `utils/`
- **Interactive Application (`dashboard/`, `.streamlit/config.toml`):** `app.py`, `navigation.py`, `theme.py`, `config.py`, `services/`, `components/`, `pages/`
- **CLI & Verification Scripts (`scripts/`):** `download_dataset.py` through `verify_experiments.py` and `run_d9_audit.py`
- **Configuration & Packaging:** `configs/default.yaml`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements-lock.txt`, `run_trafficguard.bat`, `.gitignore`
- **Automated Tests (`tests/`):** Unit, leakage, model, training, D7, dashboard AppTest, and D9 regression suites
- **Documentation & Visual Evidence (`docs/`, `experiments/`):** Technical specs, research results, QA reports, D8 visual acceptance, 11 dashboard screenshots (`docs/screenshots/*.png`), and researcher readmes
- **Lightweight Result Tables & Manifests (`results/metrics/*.csv`, `*.json`):** All aggregated metrics, protocol locks, fingerprints, and manifests

---

## 2. Excluded Artifacts (`~6.49 GB` Total Local Workspace Footprint)

Excluded cleanly via `.gitignore`:
- **Virtual Environment (`.venv/`):** `6,369.32 MB`
- **Raw & Interim Datasets (`data/raw/*.zip/*.gz`, `data/interim/*.csv`):** `0.77 MB` + `1.52 MB`
- **Prepared Sequence Archives (`data/processed/{train,validation,test}.npz`):** `22.00 MB`
- **Model Checkpoints (`checkpoints/` — 36 neural `.pt`, 6 XGBoost `.json`, pilots):** `33.52 MB`
- **Prediction Archives (`results/predictions/` — 44 compressed `.npz` + context):** `22.89 MB`
- **Rendered Plot Figures (`results/figures/`):** `13.10 MB`
- **Temporary Logs & Caches (`logs/`, `.pytest_cache/`, `__pycache__/`):** Excluded

---

## 3. User Restoration Strategy for Phase D10 Publication

Because `.venv/`, datasets, checkpoints, and prediction archives are excluded from Git, a fresh clone restores full functionality via:
1. **Environment:** Create Python 3.11 `.venv` and install `torch==2.7.1+cu118` (or CPU wheel) + `-r requirements.txt` + `pip install -e . --no-build-isolation --no-deps`.
2. **Dataset & Prepared Windows (~10s):** Run `scripts\download_dataset.py` (UCI ID 492, CC BY 4.0) followed by `scripts\prepare_dataset.py` (reproduces `train/validation/test.npz` deterministically with matching D3 fingerprint).
3. **Models & Predictions (~25–45 min GPU or release bundle):** Either attach `checkpoints/production/` (`33.52 MB`) and `results/predictions/` (`22.89 MB`) as a **GitHub Release archive** for instant dashboard live inference, OR run `scripts\run_experiments.py` + `scripts\evaluate_experiments.py` to regenerate them deterministically.
4. **Research Pages Without Checkpoints:** All `Research Overview`, `Model Comparison`, `Research Analytics`, `Architecture Explorer`, and `System Information` pages operate immediately from the tracked `results/metrics/` CSV/JSON tables even before restoring `checkpoints/production/`.
