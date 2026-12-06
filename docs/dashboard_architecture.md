# D8 dashboard architecture

`dashboard/app.py` is the sole Streamlit entrypoint. `navigation.py` registers eight callable pages and sidebar presentation defaults. `theme.py` and `components/` supply the existing dark visual system, charts, selectors, tables, and diagrams. `services/` is an adapter over the authoritative `trafficguard` package: artifact inventory, prepared window retrieval, production checkpoint loading, D4 outage simulation, live inference, D7 result loading, and exports.

The data flow is: prepared partition `.npz` → selected authentic window → frozen D4 mask generation → causal imputation and versioned features → validated production checkpoint → PyTorch `eval()`/`inference_mode()` → inverse transform with frozen training scaler. The archived prediction check reads one run and scenario from the D7 prediction store for a test sample. The app never writes to scientific artifacts or retrains models.

Streamlit caches immutable metadata and result tables with `cache_data`, prepared datasets and the frozen scaler/profiles with `cache_resource`, and at most six loaded production models with `cache_resource(max_entries=6)`. One archived run scenario is loaded on demand; all prediction arrays are never assembled into one table. Interactive single-sample inference defaults to CPU.

Core dependencies are `configs/default.yaml`, `data/processed/{train,validation,test}.npz`, `scaler.json`, `historical_profiles.json`, `checkpoints/production`, and `results/metrics`. Overview and analytics depend on D7 CSV/JSON summaries; live inference needs an individual production checkpoint and its manifest; archived comparison needs `results/predictions`. Missing dependencies are diagnosed by the artifact service. Source code paths resolve from the project root through `trafficguard.utils.config`.

`tests/integration/test_dashboard.py` exercises page rendering, production checkpoint indexing, frozen prediction equivalence, and hidden-value independence. D7 artifacts are protected by the SHA-256 inventory in `docs/d8_pre_resumption_integrity.json`.
