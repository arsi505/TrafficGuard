# TrafficGuard dashboard user guide

## Start

From the project root, run `run_trafficguard.bat` (which automatically probes `127.0.0.1` ports from `8501` using `socket.bind` and launches headless without opening a personal browser) or, in PowerShell, `./.venv/Scripts/python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8504 --server.headless true`. Open the printed `http://127.0.0.1:<port>` URL. Set `TRAFFICGUARD_PORT` before using the batch file to pin a specific port. The existing virtual environment and prepared D7 artifacts are required for live inference. No training occurs during dashboard use.

## Navigate

The sidebar contains eight pages and presentation presets. **Research Overview** summarizes the saved experiment findings and pre-test validation selection. **Dataset Explorer** filters authentic single-station records by date, partition, hour, and day type; its timeline breaks at naturally absent timestamps. **Forecasting Lab** selects an architecture, version, seed, partition, and genuine 24-hour window, then performs a live checkpoint forward pass. It displays the next-hour target, prediction, errors, latency, and same-window neural comparison. **Robustness Simulator** applies one of the D4 masks and displays observed, corrupted, and causally imputed traffic, mask, staleness, and a live forecast. **Model Comparison** filters saved D7 metrics. **Research Analytics** explores ablations, outage position and severity, held-out two-burst results, error breakdowns, and training history. **Architecture Explorer** explains the implemented layers and parameter counts. **System Information** lists artifact availability and protocol fingerprints.

The **Reproduce D7 Experiment** simulation mode uses the frozen D7 evaluation seed and sample ID. **Interactive Simulation** accepts a custom mask seed and is a demonstration only. On the test partition, the app can show the saved D7 prediction alongside the live prediction. Masked historical values shown as retrospective diagnostics never enter model inputs.

## Exports and interpretation

Forecast and simulator pages export CSV and JSON. Comparison and analytics pages export selected saved tables. Exports include model and scenario metadata and do not modify research evidence. A downloaded demonstration is separate from authoritative D7 metrics. Mean ± SD describes variation across three training seeds; SD is not a confidence interval. This dataset is one westbound I-94 station. Nominal hourly gaps are absent source records, not confirmed sensor failures. Holiday markers occur only at midnight.

## Troubleshooting

If the launcher reports a missing interpreter, restore the existing `.venv` from the project setup instructions. If a page reports an unavailable artifact, follow the recovery command in System Information; do not substitute pilot weights. If CUDA fails, select CPU. If port 8501 is in use, set `TRAFFICGUARD_PORT` to another local port. Run `./.venv/Scripts/python.exe scripts/verify_experiments.py` to inspect the frozen D7 evidence.
