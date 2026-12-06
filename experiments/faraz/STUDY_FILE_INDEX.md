# Faraz's Study-File Index (LSTM & Held-Out Outage Generalization)

Use this index to navigate the exact files relevant to your presentation pillar. All paths are verified relative repository links.

---

## 1. Essential Foundational Reading
- [Shared Learning Hub](../../docs/learning/README.md)
- [Shared Fundamentals](../../docs/learning/shared_fundamentals.md)
- [Robustness Methodology](../../docs/robustness_methodology.md)

## 2. Architecture Implementation
- [TrafficForecastModel Base Class](../../src/trafficguard/models/base.py)
- [TrafficLSTM Model](../../src/trafficguard/models/lstm.py)
- [Model Inspection Utilities](../../src/trafficguard/models/inspection.py)
- [Reliability Features (`obs_mask`, `staleness`)](../../src/trafficguard/robustness/reliability_features.py)

## 3. Mathematical Explanations
- [Faraz's Study Guide (LSTM Equations & Parameter Math)](STUDY_GUIDE.md)
- [Model Architectures Specification](../../docs/model_architectures.md)
- [Model Parameter Counts (`model_parameter_counts.csv`)](../../results/metrics/model_parameter_counts.csv)

## 4. Training Implementation
- [Training Loop (`trainer.py`)](../../src/trafficguard/training/trainer.py)
- [Validation Protocol (`validation.py`)](../../src/trafficguard/training/validation.py)
- [Training Methodology](../../docs/training_methodology.md)

## 5. Experiment Methodology
- [Experiment Protocol](../../docs/experiment_protocol.md)
- [Outage Scenarios (`scenarios.py`)](../../src/trafficguard/robustness/scenarios.py)
- [Robust Dataset (`robust_dataset.py`)](../../src/trafficguard/robustness/robust_dataset.py)

## 6. Actual Numerical Results
- [Macro Test Summary (`test_macro_summary.csv`)](../../results/metrics/test_macro_summary.csv)
- [Held-Out Generalization (`held_out_generalization.csv`)](../../results/metrics/held_out_generalization.csv)
- [Robustness Degradation (`robustness_degradation.csv`)](../../results/metrics/robustness_degradation.csv)
- [Research Findings JSON (`research_findings.json`)](../../results/metrics/research_findings.json)

## 7. Relevant Figures
- [LSTM Architecture Diagram](../../results/figures/architectures/02_lstm_architecture_diagram.png)
- [LSTM Cell Conceptual Diagram](../../results/figures/architectures/04_lstm_cell_conceptual_diagram.png)
- [Held-Out Two-Burst Example](../../results/figures/robustness/08_held_out_two_burst_example.png)
- [Held-Out Two-Burst Generalization (`E1`)](../../results/figures/experiments/E1_held_out_two_burst_generalization.png)
- [Severity Degradation Curves (`C1`)](../../results/figures/experiments/C1_severity_degradation_curves.png)

## 8. Dashboard Implementation
- [Forecasting Lab Page](../../dashboard/pages/03_forecasting_lab.py)
- [Model Comparison Page](../../dashboard/pages/05_model_comparison.py)

## 9. Presentation Preparation
- [Presentation Structure Overview](../../docs/learning/presentation_structure.md)
- [Dashboard Demo Guide](../../docs/presentation_demo_guide.md)

## 10. Viva Preparation
- [Faraz's ChatGPT Study Prompt](CHATGPT_STUDY_PROMPT.md)
- [Research Results Summary](../../docs/research_results.md)

---

## Lightweight Files to Upload to a ChatGPT Project (No Binaries Needed)
Upload these small text/CSV/JSON files into your ChatGPT Project (skip `.pt` and `.npz` binaries):
1. `docs/learning/shared_fundamentals.md`
2. `experiments/faraz/STUDY_GUIDE.md`
3. `src/trafficguard/models/lstm.py`
4. `src/trafficguard/robustness/scenarios.py`
5. `results/metrics/model_parameter_counts.csv`
6. `results/metrics/test_macro_summary.csv`
7. `results/metrics/held_out_generalization.csv`
