# TrafficGuard v1.0.0 Release Guide

**Release Version:** `v1.0.0`  
**Package File:** `dist/trafficguard-pretrained-v1.0.0.zip` (`31.16 MB`, `172` verified files)  
**Package SHA-256:** `140d36d1a7a55d4c36fd38575c39a4c389e91ce626f087c472a94bb02acbae42`  
**Manifest:** [releases/artifact_manifest.json](../releases/artifact_manifest.json)

---

## 1. What `trafficguard-pretrained-v1.0.0.zip` Contains
- **36 Production Neural Runs:** `best_model.pt`, `run_manifest.json`, and `history.csv` for `cnn`, `lstm`, `cnn_lstm` × `V1–V4` × seeds `[42, 123, 2026]`.
- **6 Fitted XGBoost Models:** `xgb_model.json` and `xgb_metadata.json` for `xgboost_standard` (`V1`) and `xgboost_robust` (`V4`) × 3 seeds.
- **Prepared Datasets & Cleaned Series:** `data/interim/traffic_cleaned.csv`, `data/processed/{train,validation,test}.npz`.
- **Archived D7 Predictions:** `results/predictions/test_shared_context.npz` + `44` compressed pickle-free prediction `.npz` files.
- **Architecture Diagrams:** `results/figures/architectures/0{1,2,3}_*.png`.

*Excluded intentionally:* `.venv` (`6.37 GB`), optimizer resume checkpoints (`latest_checkpoint.pt`), pilot checkpoints, and raw UCI zip (`restore separately via scripts/download_dataset.py` if running the full 294-file D9 hash audit).

---

## 2. Safe Checksum Verification & Restoration

```powershell
# Inspect archive & check conflicts without writing files
.\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --archive dist\trafficguard-pretrained-v1.0.0.zip --dry-run

# Restore verified artifacts (preserves matching files; blocks conflicts unless --overwrite)
.\.venv\Scripts\python.exe scripts\restore_release_artifacts.py --archive dist\trafficguard-pretrained-v1.0.0.zip
```

---

## 3. Troubleshooting
- **Missing `.venv`:** Recreate Python 3.11 `.venv` and install `requirements.txt`.
- **Conflict Error During Restore:** An existing file differs from the manifest SHA-256; inspect before passing `--overwrite`.
- **Port 8501 Unavailable on Windows:** `run_trafficguard.bat` automatically probes `8501..8599` via `socket.bind('127.0.0.1', p)` and prints the active localhost URL.
- **Application Use vs. Full Research Audit:** The pretrained package supports all 8 dashboard pages, live inference, and `test_dashboard.py`. To run the full 294-file `verify_experiments.py` inventory check, also acquire the raw dataset (`scripts/download_dataset.py`).
