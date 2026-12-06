# Arslan's Study-File Index (CNN-LSTM & Forecasting Reliability)

Use this index to navigate the exact files relevant to your presentation pillar. All paths are verified relative repository links.

---

## 1. Essential Foundational Reading
- [Shared Learning Hub](../../docs/learning/README.md)
- [Shared Fundamentals](../../docs/learning/shared_fundamentals.md)
- [Data Preprocessing Documentation](../../docs/data_preprocessing.md)
- [Robustness Methodology](../../docs/robustness_methodology.md)

## 2. Architecture Implementation
- [TrafficForecastModel Base Class](../../src/trafficguard/models/base.py)
- [TrafficCNNLSTM Hybrid Model](../../src/trafficguard/models/cnn_lstm.py)
- [Model Factory](../../src/trafficguard/models/factory.py)
- [Outage Patterns](../../src/trafficguard/robustness/patterns.py)
- [Causal Imputation](../../src/trafficguard/robustness/imputation.py)
- [Reliability Features (`obs_mask`, `staleness`)](../../src/trafficguard/robustness/reliability_features.py)
- [Outage Simulator](../../src/trafficguard/robustness/simulator.py)

## 3. Mathematical Explanations
- [Arslan's Study Guide (Math & Tensor Shapes)](STUDY_GUIDE.md)
- [Model Architectures Specification](../../docs/model_architectures.md)
- [Technical Specification](../../docs/technical_specification.md)

## 4. Training Implementation
- [Training Loop (`trainer.py`)](../../src/trafficguard/training/trainer.py)
- [Early Stopping (`early_stopping.py`)](../../src/trafficguard/training/early_stopping.py)
- [Checkpointing (`checkpointing.py`)](../../src/trafficguard/training/checkpointing.py)
- [Training Methodology](../../docs/training_methodology.md)

## 5. Experiment Methodology
- [Experiment Protocol](../../docs/experiment_protocol.md)
- [Outage Scenarios (`scenarios.py`)](../../src/trafficguard/robustness/scenarios.py)
- [Central Configuration (`default.yaml`)](../../configs/default.yaml)

## 6. Actual Numerical Results
- [Macro Test Summary (`test_macro_summary.csv`)](../../results/metrics/test_macro_summary.csv)
- [Ablation Results (`ablation_results.csv`)](../../results/metrics/ablation_results.csv)
- [Outage Position Analysis (`outage_position_analysis.csv`)](../../results/metrics/outage_position_analysis.csv)
- [Research Findings JSON (`research_findings.json`)](../../results/metrics/research_findings.json)

## 7. Relevant Figures
- [CNN-LSTM Architecture Diagram](../../results/figures/architectures/03_cnn_lstm_architecture_diagram.png)
- [Outage Patterns Comparison](../../results/figures/robustness/01_outage_patterns_comparison.png)
- [Observation Mask Visualization](../../results/figures/robustness/05_observation_mask_visualization.png)
- [Staleness Visualization](../../results/figures/robustness/06_staleness_visualization.png)
- [Paired Ablation Deltas (`D1`)](../../results/figures/experiments/D1_ablation_paired_deltas.png)
- [Outage Position Impact (`C2`)](../../results/figures/experiments/C2_outage_position_impact_v4.png)

## 8. Dashboard Implementation
- [Dashboard Entrypoint (`app.py`)](../../dashboard/app.py)
- [Research Overview Page](../../dashboard/pages/01_research_overview.py)
- [Robustness Simulator Page](../../dashboard/pages/04_robustness_simulator.py)

## 9. Presentation Preparation
- [Presentation Structure Overview](../../docs/learning/presentation_structure.md)
- [Dashboard Demo Guide](../../docs/presentation_demo_guide.md)

## 10. Viva Preparation
- [Arslan's ChatGPT Study Prompt](CHATGPT_STUDY_PROMPT.md)
- [Research Results Summary](../../docs/research_results.md)

---

## Lightweight Files to Upload to a ChatGPT Project (No Binaries Needed)
Upload these small text/CSV/JSON files into your ChatGPT Project (skip `.pt` and `.npz` binaries):
1. `docs/learning/shared_fundamentals.md`
2. `experiments/arslan/STUDY_GUIDE.md`
3. `src/trafficguard/models/cnn_lstm.py`
4. `src/trafficguard/robustness/imputation.py`
5. `src/trafficguard/robustness/reliability_features.py`
6. `results/metrics/test_macro_summary.csv`
7. `results/metrics/ablation_results.csv`
8. `results/metrics/outage_position_analysis.csv`
