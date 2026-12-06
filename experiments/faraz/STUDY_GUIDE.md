# Faraz's Study Guide: LSTM Architecture & Held-Out Outage Generalization

**Presentation Pillar:** Sequential Modeling, `TrafficLSTM`, Staleness Mechanics & Unseen `two_burst` Generalization (~14 minutes)  
**Prerequisites:** Read [Shared Fundamentals](../../docs/learning/shared_fundamentals.md) first.

---

## Structured Lecture Sequence (Beginner -> Advanced)

### Lecture 1: Sequential Data & Why Vanilla RNNs Fail
- **Sequential Data:** Traffic volume at 08:00 depends on 07:00, 06:00, and earlier hours; order matters.
- **Vanilla RNN Limitation (Vanishing Gradients):** During backpropagation through time (BPTT) across 24 steps, repeated multiplication by recurrent weight matrices and $\tanh'$ derivatives shrinks gradients exponentially, making it hard to remember dependencies from early in the 24-hour window (e.g., before a 12-hour outage).

### Lecture 2: Inside the LSTM Cell (Gates, States & Equations)
An LSTM solves vanishing gradients using an additive **cell state** highway $c_t$ controlled by three gates and a candidate state (visualized in [04_lstm_cell_conceptual_diagram.png](../../results/figures/architectures/04_lstm_cell_conceptual_diagram.png)):
1. **Forget Gate ($f_t$):** Decides what fraction of old cell memory $c_{t-1}$ to keep:
   $$f_t = \sigma(W_{if} x_t + b_{if} + W_{hf} h_{t-1} + b_{hf})$$
2. **Input Gate ($i_t$):** Decides what fraction of new information to write:
   $$i_t = \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{t-1} + b_{hi})$$
3. **Candidate Cell State ($\tilde{g}_t$):** Proposes new candidate memory in $(-1, 1)$:
   $$\tilde{g}_t = \tanh(W_{ig} x_t + b_{ig} + W_{hg} h_{t-1} + b_{hg})$$
4. **Cell State Update ($c_t$):** Additive update (prevents gradient vanishing!):
   $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{g}_t$$
5. **Output Gate ($o_t$) & Hidden State ($h_t$):** Exposes filtered memory:
   $$o_t = \sigma(W_{io} x_t + b_{io} + W_{ho} h_{t-1} + b_{ho}), \qquad h_t = o_t \odot \tanh(c_t)$$

### Lecture 3: TrafficGuard `TrafficLSTM` Implementation & Parameter Math
- **Source Class:** `TrafficLSTM` in [lstm.py](../../src/trafficguard/models/lstm.py), diagram in [02_lstm_architecture_diagram.png](../../results/figures/architectures/02_lstm_architecture_diagram.png).
- **Forward Pass:**
  1. Input `x`: `(B, 24, F)` (`F in {7, 8, 9}`)
  2. `nn.LSTM(input_size=F, hidden_size=64, num_layers=1, batch_first=True, bidirectional=False)` -> `seq_out` `(B, 24, 64)`
  3. Final timestep `seq_out[:, -1, :]` -> `(B, 64)`
  4. `fc1` (`Linear(64 -> 32)`) + `ReLU` -> `(B, 32)`
  5. `fc_out` (`Linear(32 -> 1)`) -> `(B, 1)`
- **Exact Parameter Calculation** (verified in [model_parameter_counts.csv](../../results/metrics/model_parameter_counts.csv)):
  - PyTorch `nn.LSTM` has 4 gates ($i, f, g, o$), each with input weights $(H \times F)$, hidden weights $(H \times H)$, and two bias vectors $(H + H)$:
    $$P_{\text{LSTM}} = 4 \times (F \cdot H + H^2 + 2H)$$
  - For $H = 64$, $F = 7$ (`V1`/`V2`): $4 \times (7 \cdot 64 + 64^2 + 128) = 4 \times 4,672 = 18,688$.
  - Plus MLP head: `fc1` $(64 \times 32 + 32 = 2,080)$ + `fc_out` $(32 \times 1 + 1 = 33)$ = $2,113$.
  - **Total `V1`/`V2` (`F=7`):** **`20,801`**
  - **Total `V3` (`F=8`):** **`21,057`** (`+256` = $4 \times 64$)
  - **Total `V4` (`F=9`):** **`21,313`** (`+256` = $4 \times 64$)
  - *Notice `TrafficLSTM` is the lightest neural architecture in TrafficGuard (~21k parameters vs ~28k CNN-LSTM and ~56k CNN).*

### Lecture 4: Missingness-Aware Sequential Forecasting & `V1–V4` Results
- **Why `V3` & `V4` help an LSTM:** Reading `obs_mask` ($m_t = 0$) tells the forget gate $f_t$ and input gate $i_t$ to distrust imputed traffic and rely on calendar features (`hour_sin/cos`, `dow_sin/cos`) and preserved cell memory $c_{t-1}$.
- **Genuine LSTM Results** ([test_macro_summary.csv](../../results/metrics/test_macro_summary.csv)):
  - `V1`: Clean `264.06 ± 38.00`, Primary Outage `587.33 ± 32.60`, Held-Out `420.10 ± 22.77`, All-21 **`540.09 ± 18.80`**
  - `V2`: Clean `228.28 ± 35.30`, Primary Outage `259.32 ± 36.74`, Held-Out `252.78 ± 28.74`, All-21 **`256.59 ± 35.10`**
  - `V3`: Clean `177.44 ± 6.95`, Primary Outage `205.66 ± 4.18`, Held-Out `207.68 ± 8.35`, All-21 **`204.70 ± 5.03`**
  - `V4`: Clean `174.17 ± 0.94`, Primary Outage `202.43 ± 3.97`, Held-Out **`201.33 ± 4.26`**, All-21 **`200.88 ± 3.79`**

### Lecture 5: Architecture-Specific Staleness & Held-Out `two_burst` Generalization
- **Unseen Generalization Protocol** ([scenarios.py](../../src/trafficguard/robustness/scenarios.py)): During `V2–V4` training, models ONLY see single contiguous outages (`early`, `middle`, `recent`). At test time, they are evaluated on **`two_burst` (`k in {3, 6, 9, 12}`)**—two separate outage bursts never seen during training! (Visualized in [08_held_out_two_burst_example.png](../../results/figures/robustness/08_held_out_two_burst_example.png) and [E1_held_out_two_burst_generalization.png](../../results/figures/experiments/E1_held_out_two_burst_generalization.png)).
- **Key Architecture-Specific Finding:**
  - **Staleness (`V3 -> V4`)** improved **LSTM** across every regime (All-21 MAE `204.70 -> 200.88`, Held-out `207.68 -> 201.33`), whereas it worsened aggregate primary outage performance for `CNN` and `CNN-LSTM`. Why? Because `nn.LSTM` processes the time axis step-by-step, allowing its gates to directly modulate memory decay as `staleness` grows across consecutive missing hours.
  - **Held-Out Comparison:** `LSTM V4` is the **best neural model** on held-out `two_burst` (`201.33 ± 4.26` MAE, beating `CNN-LSTM V3` `202.96` and `CNN V3` `203.33`), while **`XGBoost Robust V4`** achieves the best overall held-out MAE (`193.96 ± 2.60`).

### Lecture 6: Dashboard Demonstration Workflow
- Use [03_forecasting_lab.py](../../dashboard/pages/03_forecasting_lab.py) and [05_model_comparison.py](../../dashboard/pages/05_model_comparison.py) to compare `LSTM V1` vs `LSTM V4` on `two_burst_k12`.

---

## Likely Technical Viva Questions
1. *How does the LSTM cell state $c_t$ mitigate vanishing gradients compared to a vanilla RNN?*
2. *Show how `21,313` parameters are calculated for `TrafficLSTM V4` (`F=9, H=64`).*
3. *Why was `two_burst` held out from training, and how did `LSTM V4` perform on it relative to `CNN V3` and `XGBoost Robust V4`?*
4. *Why did adding `staleness` (`V4`) help `TrafficLSTM` while hurting aggregate `TrafficCNN` and `TrafficCNNLSTM`?*
5. *What is the difference between `hidden_size` (`64`) and `dense_hidden_size` (`32`) in `TrafficLSTM`?*
