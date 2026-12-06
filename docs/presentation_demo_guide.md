# TrafficGuard presentation demonstration

Use the sidebar presentation presets to set an architecture and outage pattern. The default test window index 1000 was fixed without consulting model outcomes; select other windows by timestamp or index to avoid implying one example is representative. Begin with Research Overview and explain that CNN V3 was selected on validation before the final test, while final test rankings are retrospective.

**Arslan:** Research Overview → Architecture Explorer, CNN-LSTM tab → Robustness Simulator, recent outage → reveal observation mask and staleness columns → Research Analytics ablation. Explain that V4 staleness did not improve CNN-LSTM on average in the saved primary outage results.

**Faraz:** Architecture Explorer, LSTM tab → Forecasting Lab, LSTM V4 → Robustness Simulator, held-out two-burst → Research Analytics held-out tab. Explain that LSTM V4 led the neural models on held-out mean MAE, while robust XGBoost led all methods.

**Faria:** Architecture Explorer, CNN tab → Forecasting Lab, CNN V3 → Model Comparison and benchmark section → Research Overview. Explain the validation selection, overall 21-scenario ranking, parameter count, and recorded batch latency. Do not equate the measured one-window UI latency to the archived batch benchmark.

When presenting a custom seed, call it an interactive simulation, separate from frozen D7 evaluation. Save exports locally if needed; neither mode alters the original evidence.
