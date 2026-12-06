# Faria's Study-File Index (1D-CNN & Computational Efficiency)

Use this index to navigate the exact files relevant to your presentation pillar. All paths are verified relative repository links.

---

## 1. Essential Foundational Reading
- [Shared Learning Hub](../../docs/learning/README.md)
- [Shared Fundamentals](../../docs/learning/shared_fundamentals.md)
- [Model Architectures Specification](../../docs/model_architectures.md)

## 2. Architecture Implementation
- [TrafficForecastModel Base Class](../../src/trafficguard/models/base.py)
- [TrafficCNN Model](../../src/trafficguard/models/cnn.py)
- [Conventional Baselines (`baselines.py`)](../../src/trafficguard/evaluation/baselines.py)

## 3. Mathematical Explanations
- [Faria's Study Guide (1D Conv, Receptive Field & Efficiency)](STUDY_GUIDE.md)
- [Model Parameter Counts (`model_parameter_counts.csv`)](../../results/metrics/model_parameter_counts.csv)

## 4. Training Implementation
- [Training Loop (`trainer.py`)](../../src/trafficguard/training/trainer.py)
- [Device Selection (`device.py`)](../../src/trafficguard/training/device.py)
- [Training Methodology](../../docs/training_methodology.md)

## 5. Experiment Methodology
- [Experiment Protocol](../../docs/experiment_protocol.md)
- [Evaluator (`evaluator.py`)](../../src/trafficguard/evaluation/evaluator.py)

## 6. Actual Numerical Results
- [Macro Test Summary (`test_macro_summary.csv`)](../../results/metrics/test_macro_summary.csv)
- [Model Benchmark (`model_benchmark.csv`)](../../results/metrics/model_benchmark.csv)
- [Baseline Comparison (`baseline_comparison.csv`)](../../results/metrics/baseline_comparison.csv)
- [Research Findings JSON (`research_findings.json`)](../../results/metrics/research_findings.json)

## 7. Relevant Figures
- [CNN Architecture Diagram](../../results/figures/architectures/01_cnn_architecture_diagram.png)
- [Parameter Count Comparison](../../results/figures/architectures/05_parameter_count_comparison.png)
- [Inference Latency CPU vs. CUDA](../../results/figures/architectures/06_inference_latency_cpu_vs_cuda.png)
- [Baseline Comparison (`F1`)](../../results/figures/experiments/F1_baseline_comparison.png)
- [Accuracy–Efficiency Pareto (`F2`)](../../results/figures/experiments/F2_accuracy_efficiency_pareto.png)

## 8. Dashboard Implementation
- [Research Analytics Page](../../dashboard/pages/06_research_analytics.py)
- [Architecture Explorer Page](../../dashboard/pages/07_architecture_explorer.py)

## 9. Presentation Preparation
- [Presentation Structure Overview](../../docs/learning/presentation_structure.md)
- [Dashboard Demo Guide](../../docs/presentation_demo_guide.md)

## 10. Viva Preparation
- [Faria's ChatGPT Study Prompt](CHATGPT_STUDY_PROMPT.md)
- [Research Results Summary](../../docs/research_results.md)

---

## Lightweight Files to Upload to a ChatGPT Project (No Binaries Needed)
Upload these small text/CSV/JSON files into your ChatGPT Project (skip `.pt` and `.npz` binaries):
1. `docs/learning/shared_fundamentals.md`
2. `experiments/faria/STUDY_GUIDE.md`
3. `src/trafficguard/models/cnn.py`
4. `src/trafficguard/evaluation/baselines.py`
5. `results/metrics/model_parameter_counts.csv`
6. `results/metrics/model_benchmark.csv`
7. `results/metrics/test_macro_summary.csv`
8. `results/metrics/baseline_comparison.csv`
