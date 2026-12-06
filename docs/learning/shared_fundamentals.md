# Shared Deep Learning & Time-Series Fundamentals

This guide explains every foundational concept needed to understand **TrafficGuard**, written in plain English and anchored to exact files in the repository. Where numerical examples are shown for intuition, they are clearly marked as **illustrative examples**; all reported project metrics are **genuine TrafficGuard results**.

---

## 1. Artificial Intelligence, Machine Learning, and Deep Learning

- **Artificial Intelligence (AI):** Any computer system designed to perform tasks associated with human intelligence, such as forecasting future traffic demand.
- **Machine Learning (ML):** A subset of AI where computers learn patterns from historical data instead of following hand-written `if/else` rules. In TrafficGuard, **XGBoost** (`xgboost_standard`, `xgboost_robust` in [baselines.py](../../src/trafficguard/evaluation/baselines.py)) is a classical tree-based ML baseline.
- **Deep Learning (DL):** A subset of ML that uses multi-layer artificial neural networks to learn hierarchical representations directly from sequential inputs. TrafficGuard implements three PyTorch deep learning models: `TrafficCNN`, `TrafficLSTM`, and `TrafficCNNLSTM` in [src/trafficguard/models/](../../src/trafficguard/models/).

---

## 2. Building Blocks of a Neural Network

### Artificial Neurons, Weights, and Biases
An artificial neuron takes an input vector $\mathbf{x} = [x_1, x_2, \dots, x_n]$, multiplies each input by a learnable **weight** $w_i$, adds a learnable **bias** $b$, and applies an **activation function** $\phi(\cdot)$:
$$y = \phi\left(\sum_{i=1}^{n} w_i x_i + b\right)$$
- **Illustrative Example:** Suppose a neuron receives 2 inputs: standardized traffic `1.2` and hour-sin `0.5`, with weights `[0.8, -0.4]` and bias `0.1`. The weighted sum is `(1.2 × 0.8) + (0.5 × -0.4) + 0.1 = 0.96 - 0.20 + 0.10 = 0.86`.

### Activation Functions (`ReLU`, `sigmoid`, `tanh`)
Without non-linear activation functions, stacking multiple linear layers collapses into a single linear equation.
- **ReLU (Rectified Linear Unit):** $\text{ReLU}(z) = \max(0, z)$. Used in `TrafficCNN`, `TrafficLSTM`, and `TrafficCNNLSTM` hidden layers because it is fast and avoids saturation for positive values.
- **Sigmoid ($\sigma$) and Hyperbolic Tangent ($\tanh$):** Used inside LSTM gates (`nn.LSTM`) to squash values to $(0, 1)$ (gate openness) and $(-1, 1)$ (candidate state).

### Forward Propagation
Passing an input tensor `(B, L, F)` (batch size `B`, sequence length `L = 24`, features `F in {7, 8, 9}`) step by step through the layers to produce a prediction $\hat{y}$ of shape `(B, 1)`.

---

## 3. Training a Neural Network

### Loss Function & Mean Squared Error (MSE)
A **loss function** measures how wrong the model's predictions are during training. TrafficGuard trains neural models using **Mean Squared Error (MSE)** in standardized units (see [trainer.py](../../src/trafficguard/training/trainer.py)):
$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$
Squaring the error penalizes large forecasting mistakes more heavily than small ones.

### Backpropagation, Gradient Descent, and Adam
- **Backpropagation:** Uses the chain rule of calculus (`loss.backward()` in PyTorch) to compute how much each weight contributed to the loss ($\frac{\partial \mathcal{L}}{\partial w}$).
- **Gradient Descent:** Updates weights in the opposite direction of the gradient to reduce loss: $w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w}$, where $\eta$ is the learning rate.
- **Adam Optimizer:** An adaptive gradient optimizer configured in [default.yaml](../../configs/default.yaml) (`lr = 0.001`) that maintains per-parameter moving averages of both gradients and squared gradients, enabling faster and steadier convergence than plain SGD.

### Epochs, Batches, Overfitting, and Early Stopping
- **Batch:** A subset of training windows (`batch_size = 64`) processed together before one weight update.
- **Epoch:** One complete pass through all training windows (max `30` epochs in TrafficGuard).
- **Training, Validation, and Test Splits:**
  - **Training (`60%`, `22,824` windows):** Used to update model weights.
  - **Validation (`20%`, `7,541` windows):** Used to select the best checkpoint and stop early.
  - **Test (`20%`, `7,733` windows):** Held completely untouched until final evaluation.
- **Overfitting & Early Stopping:** When a model memorizes training noise, training loss keeps dropping while validation loss stops improving. TrafficGuard's [early_stopping.py](../../src/trafficguard/training/early_stopping.py) monitors validation loss/MAE (`patience = 5`) and restores the best checkpoint (`best_model.pt`).

---

## 4. Time-Series Forecasting & TrafficGuard Data Pipeline

### Sliding Windows
TrafficGuard converts the continuous hourly time series into supervised `(X, y)` pairs using a **24-hour lookback window** (`L = 24`) to predict the **next 1 hour** (`t + 1`) — implemented in [windowing.py](../../src/trafficguard/data/windowing.py).
- **Important:** Only contiguous 25-hour blocks without natural timestamp gaps become windows, yielding `38,098` valid windows from `40,575` cleaned hourly rows.

### Feature Engineering & Cyclical Encodings
Each timestep in `V1`/`V2` has `F = 7` features ([features.py](../../src/trafficguard/data/features.py)):
1. `traffic_volume` (standardized)
2. `hour_sin`, `hour_cos` ($\sin(2\pi h / 24), \cos(2\pi h / 24)$ — preserves that 23:00 is adjacent to 00:00)
3. `dow_sin`, `dow_cos` (day-of-week cyclical encoding)
4. `is_weekend` (0 or 1)
5. `is_holiday` (0 or 1)

`V3` adds **observation mask** `obs_mask` ($F = 8$), and `V4` adds **normalized staleness** `staleness` ($F = 9$) via [reliability_features.py](../../src/trafficguard/robustness/reliability_features.py).

### Standardization & Data Leakage Prevention
- **Standardization (Z-score):** $z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$ implemented in [scaling.py](../../src/trafficguard/data/scaling.py).
- **Data Leakage:** Allowing future information or validation/test statistics to influence training inputs. TrafficGuard prevents leakage strictly:
  1. **Chronological Splitting** ([splitting.py](../../src/trafficguard/data/splitting.py)): Never shuffles across time before splitting.
  2. **Train-Only Statistics:** Scaler mean/std and historical fallback profiles (`(day_of_week, hour)` medians) are fit **only** on the training split.
  3. **Causal Imputation** ([imputation.py](../../src/trafficguard/robustness/imputation.py)): Missing values at timestep $t$ are filled using only past observed values ($< t$) or training-only fallback profiles—never future timesteps ($> t$).

---

## 5. Evaluation Metrics: MAE and RMSE

Final evaluation inverse-transforms predictions back to **vehicles per hour (v/h)** ([metrics.py](../../src/trafficguard/evaluation/metrics.py)):
- **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |\hat{y}_i - y_i|$$
  Directly interpretable as average hourly error in vehicles/hour.
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2}$$
  Penalizes large spike errors (such as rush-hour misses) more heavily than MAE, which is why RMSE is always $\ge$ MAE.
