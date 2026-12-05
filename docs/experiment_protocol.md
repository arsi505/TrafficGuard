# TrafficGuard Experiment Protocol & CLI Reference (D7 Plan)

Generated in Phase D6 (`2026-12-05`)  
Machine-readable registry: [results/metrics/experiment_registry.json](../results/metrics/experiment_registry.json)  
Validation protocol manifest: [results/metrics/validation_protocol_manifest.json](../results/metrics/validation_protocol_manifest.json)

---

## 1. Planned Experimental Matrix

- **Neural Network Runs (`36`):** `3` architectures (`cnn`, `lstm`, `cnn_lstm`) × `4` versions (`V1`, `V2`, `V3`, `V4`) × `3` seeds (`42`, `123`, `2026`).
- **Conventional Baselines (`8`):** `persistence` (`1`), `seasonal_average` (`1`), `xgboost_standard` (`3` seeds), `xgboost_robust` (`3` seeds).
- **Evaluation Scenarios (`21`):** `17` primary conditions (`clean` + `{random, early, middle, recent} × {3, 6, 9, 12}`) + `4` held-out generalization conditions (`two_burst × {3, 6, 9, 12}`).
- **Planned D7 Evaluations:**
  - Neural primary: `36 × 17 = 612`
  - Neural held-out: `36 × 4 = 144`
  - Neural total: `756`
  - Baseline total: `8 × 21 = 168`

---

## 2. Final Test-Data Isolation Policy

- Training (`train_single_experiment`), baseline fitting (`XGBoostTrafficBaseline.fit_from_robust_dataset`), early stopping, and checkpoint selection strictly permit `train` and `validation` splits only; requests targeting `test` raise `ValueError`.
- Held-out `two_burst` scenarios are excluded from training augmentation, shared validation, early stopping, and hyperparameter selection.
- The first formal evaluation on `data/processed/test.npz` occurs in Phase D7 after all configurations and checkpoints are frozen.

---

## 3. Verified Production & Pilot CLI Commands

```powershell
# 1. Plan & dry-run inspect the full 36-run + 8-baseline experiment registry
.\.venv\Scripts\python.exe scripts\plan_experiments.py --dry-run

# 2. Generate experiment_registry.json and inspect production run statuses
.\.venv\Scripts\python.exe scripts\plan_experiments.py --status

# 3. Train one production (architecture, version, seed) run (auto device)
.\.venv\Scripts\python.exe scripts\train_model.py --arch cnn_lstm --version v4 --seed 42 --mode production

# 4. Explicit CPU training or explicit CUDA training
.\.venv\Scripts\python.exe scripts\train_model.py --arch cnn --version v4 --seed 42 --mode production --device cpu
.\.venv\Scripts\python.exe scripts\train_model.py --arch lstm --version v4 --seed 42 --mode production --device cuda:0

# 5. Resume an interrupted run (never repeats completed epochs)
.\.venv\Scripts\python.exe scripts\train_model.py --arch cnn_lstm --version v4 --seed 42 --mode production --resume

# 6. Run an isolated pilot experiment (stored under checkpoints/pilot/)
.\.venv\Scripts\python.exe scripts\train_model.py --arch cnn_lstm --version v4 --seed 42 --mode pilot --max-epochs 2

# 7. Validate an existing best_model.pt checkpoint
.\.venv\Scripts\python.exe scripts\train_model.py --arch cnn_lstm --version v4 --seed 42 --mode pilot --validate-checkpoint

# 8. Fit/evaluate a single XGBoost baseline (e.g., pilot 30 trees or production 300 trees)
.\.venv\Scripts\python.exe scripts\train_baselines.py --baseline xgboost_robust --seed 42 --mode pilot --n-estimators 30

# 9. Run complete D6 verification suite (pilots, resume check, CPU smoke, 5 figures)
.\.venv\Scripts\python.exe scripts\verify_training.py

# 10. Lock D7 protocol, execute 36 neural + 8 baseline runs, evaluate 924 test combinations, analyze & verify
.\.venv\Scripts\python.exe scripts\run_experiments.py --lock-only
.\.venv\Scripts\python.exe scripts\run_experiments.py --device cuda:0
.\.venv\Scripts\python.exe scripts\evaluate_experiments.py --device cuda:0
.\.venv\Scripts\python.exe scripts\analyze_results.py
.\.venv\Scripts\python.exe scripts\generate_research_figures.py
.\.venv\Scripts\python.exe scripts\verify_experiments.py
```
