# TrafficGuard Presentation Responsibility Overview

This document coordinates the ~42-minute academic presentation across **Arslan**, **Faraz**, and **Faria** (~14 minutes each), avoiding overlap while ensuring smooth transitions and a cohesive research narrative.

> [!NOTE]
> All three participants share responsibility for understanding the core project problem, dataset, `V1–V4` methodology, and final results. Each presenter leads one specialized architectural and experimental pillar.

---

## 1. Presentation Order & Timing (~42 Minutes Total)

| Order | Presenter | Duration | Primary Pillar | Core Models & Artifacts |
| :---: | --- | :---: | --- | --- |
| **1** | **Arslan** | ~14 min | System Overview, Outage Simulation, `V1–V4` Reliability Pipeline & **CNN-LSTM** | `TrafficCNNLSTM`, `simulator.py`, `imputation.py`, `reliability_features.py` |
| **2** | **Faraz** | ~14 min | Sequential Modeling, **LSTM** Mechanics, Staleness & **Held-Out Generalization** | `TrafficLSTM`, `nn.LSTM`, `two_burst` scenarios, `E1` / `C2` figures |
| **3** | **Faria** | ~14 min | **1D-CNN** Architecture, **Overall Accuracy Winner (`CNN V3`)**, **Efficiency** & Final Conclusions | `TrafficCNN`, `model_benchmark.csv`, `F1` / `F2` Pareto & latency figures |

---

## 2. Shared Knowledge Required from Everyone

Every presenter must be able to answer viva questions on:
- **Dataset:** UCI Metro Interstate Traffic Volume (`48,204` raw -> `40,575` clean hourly -> `38,098` contiguous 24h->1h windows, chronological `60/20/20` split).
- **Leakage Controls:** Train-only Z-score scaler, train-only `(dow, hour)` fallback profiles, causal forward-fill imputation (no future peeking).
- **Configurations:** `V1` (clean train, zero-fill), `V2` (50/50 mixed outage train, causal impute), `V3` (`V2` + `obs_mask`), `V4` (`V3` + normalized `staleness`).
- **Headline Finding:** `CNN V3` is the best overall neural model (`195.48 ± 6.75` all-21 MAE); `XGBoost Robust V4` leads held-out `two_burst` (`193.96 ± 2.60`); `LSTM V4` leads held-out neural (`201.33 ± 4.26`); `CNN-LSTM` is competitive (`201.80 ± 6.23` at `V3`) but not the overall winner.

---

## 3. Section Boundaries & Smooth Transitions

### Part 1: Arslan (~14 minutes)
- **Owns:** Motivation (sensor outages break standard forecasters), UCI dataset & preprocessing, outage simulation (`early`, `middle`, `recent`, `k in {3,6,9,12}`), causal imputation + `obs_mask` + `staleness`, `TrafficCNNLSTM` hybrid architecture (`Conv1d -> LSTM -> MLP`, `27,905–28,097` params), ablation (`V1 -> V2 -> V3 -> V4` and outage position impact).
- **Live Demo:** Dashboard **Overview** + **Robustness Simulator** (show `XGBoost Standard V1` collapsing on `recent_k12` vs. `V3`/`V4` recovering).
- **Transition to Faraz:** *"While CNN-LSTM combines local filtering with sequence memory, our ablation revealed that staleness helped a pure recurrent model even more than the hybrid—and that brings us to Faraz, who will examine how LSTM processes sequences and generalizes to unseen two-burst outages."*

### Part 2: Faraz (~14 minutes)
- **Owns:** Sequential data & RNN vanishing-gradient limits, LSTM gates (forget, input, candidate, output) and cell/hidden states, `TrafficLSTM` (`20,801–21,313` params), why staleness (`V3 -> V4`) uniquely improved LSTM (`204.70 -> 200.88` all-21 MAE) while hurting CNN/CNN-LSTM, and **held-out `two_burst` generalization** (`LSTM V4` `201.33 ± 4.26` MAE vs `XGBoost Robust V4` `193.96 ± 2.60`).
- **Live Demo:** Dashboard **Forecasting Lab** or **Model Comparison** filtered to `two_burst` scenarios.
- **Transition to Faria:** *"LSTM achieved strong held-out generalization with the fewest parameters, but in deep learning accuracy is only half the story—computational efficiency and overall robustness matter too. Faria will now present the 1D-CNN architecture, our overall winning neural model, and the accuracy–efficiency trade-off."*

### Part 3: Faria (~14 minutes)
- **Owns:** 1D convolution mechanics (kernels, stride, padding, receptive fields, feature maps, flattening), `TrafficCNN` (`56,129–56,321` params), why `CNN V3` achieved the best overall neural MAE (`195.48 ± 6.75` v/h), CPU vs. CUDA latency & throughput (`0.298 ms` single CPU, `196,621 samples/s` batch CUDA), conventional baseline comparison (`XGBoost Standard`, `XGBoost Robust`, `Seasonal Average`, `Persistence`), and overall project conclusions/limitations.
- **Live Demo:** Dashboard **Architecture Explorer** + **Research Analytics** (Pareto accuracy-vs-latency view).

---

## 4. Key Figures by Presenter

- **Arslan:** `results/figures/architectures/03_cnn_lstm_architecture_diagram.png`, `results/figures/robustness/01_outage_patterns_comparison.png`, `results/figures/experiments/D1_ablation_paired_deltas.png`, `results/figures/experiments/C2_outage_position_impact_v4.png`.
- **Faraz:** `results/figures/architectures/02_lstm_architecture_diagram.png`, `results/figures/architectures/04_lstm_cell_conceptual_diagram.png`, `results/figures/experiments/E1_held_out_two_burst_generalization.png`.
- **Faria:** `results/figures/architectures/01_cnn_architecture_diagram.png`, `results/figures/architectures/05_parameter_count_comparison.png`, `results/figures/architectures/06_inference_latency_cpu_vs_cuda.png`, `results/figures/experiments/F1_baseline_comparison.png`, `results/figures/experiments/F2_accuracy_efficiency_pareto.png`.
