# TrafficGuard Reproducibility Guide

This guide documents two supported pathways for reproducing TrafficGuard on Windows 11 (Python `3.11`), supporting both CPU-only execution and optional CUDA GPU acceleration.

---

## Pathway A — Run the Pretrained Application (No Retraining)

1. **Create a Python 3.11 Virtual Environment & Install CPU Dependencies:**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
   .\.venv\Scripts\pip.exe install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\pip.exe install -r requirements.txt
   .\.venv\Scripts\pip.exe install -e . --no-build-isolation --no-deps
   ```
   *(Optional CUDA 11.8 GPU build: `.\.venv\Scripts\pip.exe install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118`.)*

2. **Restore Verified Pretrained Release Artifacts:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --archive dist\trafficguard-pretrained-v1.0.0.zip --dry-run
   .\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --archive dist\trafficguard-pretrained-v1.0.0.zip
   ```
   This restores all `36` production neural `best_model.pt` checkpoints, `6` XGBoost models, `traffic_cleaned.csv`, `train/validation/test.npz`, `44` archived prediction `.npz` files, and architecture diagrams with per-file SHA-256 verification.

3. **Launch TrafficGuard Locally:**
   ```powershell
   .\run_trafficguard.bat
   ```
   Or manually:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8504 --server.headless true
   ```

---

## Pathway B — Reproduce the Complete Scientific Experiments

1. **Install Development Dependencies:** `.\.venv\Scripts\pip.exe install -r requirements-dev.txt`
2. **Acquire & Audit Official UCI Dataset (`CC BY 4.0`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\download_dataset.py
   .\.venv\Scripts\python.exe scripts\audit_dataset.py
   .\.venv\Scripts\python.exe scripts\explore_dataset.py
   ```
3. **Prepare Leakage-Safe Sequences & Verify Robustness/Models:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\prepare_dataset.py
   .\.venv\Scripts\python.exe scripts\verify_robustness.py
   .\.venv\Scripts\python.exe scripts\verify_models.py
   ```
4. **Execute 36 Neural Runs, 8 Baselines & 924 Test Evaluations:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_experiments.py --lock-only
   .\.venv\Scripts\python.exe scripts\run_experiments.py --device auto
   .\.venv\Scripts\python.exe scripts\evaluate_experiments.py --device auto
   .\.venv\Scripts\python.exe scripts\analyze_results.py
   .\.venv\Scripts\python.exe scripts\generate_research_figures.py
   .\.venv\Scripts\python.exe scripts\verify_experiments.py
   .\.venv\Scripts\python.exe scripts\run_d9_audit.py
   ```

> **Cross-Platform Determinism Note:** TrafficGuard sets Python, NumPy, and PyTorch seeds (`42, 123, 2026`), but minor floating-point variations may occur across different CPU architectures, PyTorch builds, or GPU drivers; bitwise-identical weights are not promised across untested OS/hardware combinations.
