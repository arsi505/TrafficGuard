# TrafficGuard Environment Report (Phase D1)

Verified on: `2026-12-05`

---

## 1. Detected Hardware

| Component | Detected Value |
| :--- | :--- |
| **Operating System** | Microsoft Windows 11 Pro (`10.0.26300`, 64-bit, Build `26300`) |
| **CPU** | Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz (6 physical cores / 12 logical processors, 2592 MHz) |
| **System RAM** | 15.92 GB |
| **Workspace Drive (`D:`)** | 67.2 GB used / 592.8 GB free |
| **GPU** | NVIDIA GeForce GTX 1650 (WDDM, Compute Capability `7.5`) |
| **Dedicated GPU Memory** | 4096 MiB (4.0 GB) |
| **NVIDIA Driver Version** | `462.30` (`27.21.14.6230`) |
| **Driver-Reported Max CUDA API** | `11.2` (`nvidia-smi`) |
| **Standalone CUDA Toolkit (`nvcc`)** | Not installed (`nvcc not found`) |

---

## 2. System Software & Python Environment

- **Git:** `git version 2.45.1.windows.1` (initialized local repository at `D:\TrafficGuard` on branch `main`; no remote configured)
- **PowerShell Execution Policy:** `CurrentUser = RemoteSigned` (all other scopes `Undefined`)
- **System Python Installations Detected:**
  - `C:\Python314\python.exe` — Python `3.14.5` (default `py` launcher target; skipped in favor of 3.11 for ML/PyTorch wheel compatibility)
  - `C:\Users\LEGION\AppData\Local\Programs\Python\Python311\python.exe` — Python `3.11.9` *(Selected)*
  - `C:\msys64\mingw64\bin\python.exe` (MSYS2 Python in `PATH`)
- **Project Virtual Environment:** `D:\TrafficGuard\.venv`
  - **Interpreter:** `D:\TrafficGuard\.venv\Scripts\python.exe` (`CPython 3.11.9`)
  - **Pip:** `pip 26.3` from `D:\TrafficGuard\.venv\Lib\site-packages\pip`
  - **Packaging Tools:** `setuptools 84.2.1`, `wheel 0.48.0`

---

## 3. PyTorch & Hardware Acceleration Selection

- **Selected Build:** `torch==2.7.1+cu118` installed from `https://download.pytorch.org/whl/cu118`
- **Compatibility Rationale:** Although Driver `462.30` reports CUDA `11.2` in `nvidia-smi` (and lacks support for CUDA 12.x wheels), NVIDIA's CUDA 11.x minor-version compatibility supports CUDA 11.8 runtime libraries on Windows drivers `>= 452.39`.
- **Actual Verification Results:**
  - `torch.cuda.is_available()` -> `True`
  - `torch.version.cuda` -> `11.8`
  - `torch.cuda.device_count()` -> `1`
  - `torch.cuda.get_device_properties(0).name` -> `GeForce GTX 1650`
  - `total_memory` -> `4096.0 MB`
  - Verified CUDA tensor allocation, matrix multiplication, `Conv1d` + `LSTM` + `Linear` forward/backward pass, automatic differentiation, and `Adam` optimizer parameter update on `cuda:0`, as well as full CPU fallback execution on `cpu`.
- **Default Device Policy:** `configs/default.yaml` sets `training.device: auto`, which resolves to `cuda` on this workstation while remaining portable to `cpu`-only hosts.

---

## 4. Installed Dependencies & Compatibility

`pip check` output: **`No broken requirements found.`**

| Category | Package | Installed Version |
| :--- | :--- | :--- |
| Deep Learning | `torch` | `2.7.1+cu118` |
| Data Engineering | `numpy` | `2.4.6` |
| Data Engineering | `pandas` | `3.1.2` |
| Data Engineering | `scipy` | `1.17.1` |
| ML & Evaluation | `scikit-learn` | `1.9.1` |
| ML & Evaluation | `xgboost` | `3.2.0` |
| Visualization | `matplotlib` | `3.11.2` |
| Visualization | `seaborn` | `0.13.2` |
| Visualization | `plotly` | `7.2.0` |
| Application | `streamlit` | `1.68.0` |
| Configuration & Utils | `PyYAML` | `6.0.4` |
| Configuration & Utils | `tqdm` | `4.70.1` |
| Configuration & Utils | `psutil` | `7.2.2` |
| Configuration & Utils | `requests` | `2.34.2` |
| Tracking & Notebooks | `tensorboard` | `2.22.0` |
| Tracking & Notebooks | `jupyterlab` | `4.6.7` |
| Tracking & Notebooks | `ipykernel` | `7.4.0` |
| Testing & Linting | `pytest` | `9.2.0` |
| Testing & Linting | `pytest-cov` | `7.1.0` |
| Testing & Linting | `ruff` | `0.17.6` |
| Project Package (Editable) | `trafficguard` | `0.1.0` |

Dependency manifests are recorded in `requirements.txt`, `requirements-dev.txt`, and `requirements-lock.txt`.

---

## 5. Verification Evidence

All D1 verification commands were executed using `D:\TrafficGuard\.venv\Scripts\python.exe` and passed:

1. **Dependency Check (`pip check`):** `No broken requirements found.`
2. **Environment Verification Script (`scripts/verify_environment.py`):**
   - `OVERALL PASSED: True`
   - Machine-readable report generated at `logs/environment_verification.json`
   - Verified Python executable (`in_project_venv: true`), all 21 required imports, CPU & CUDA smoke tests (`matmul_ok`, `autograd_ok`, `optimizer_step_ok`), all required directories, writable output directories, and `configs/default.yaml` parsing.
3. **Automated Smoke Tests (`python -m pytest`):**
   - `5 passed in 6.72s` (`test_package_import`, `test_default_config_parsing`, `test_required_directory_structure`, `test_pytorch_cpu_execution`, `test_pytorch_cuda_execution`)
4. **Linting & Formatting (`ruff check .` & `ruff format --check .`):**
   - `ruff check .` -> `All checks passed!`
   - `ruff format --check .` -> `12 files already formatted`
