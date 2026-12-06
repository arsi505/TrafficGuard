"""Page 8 — System Information."""

from __future__ import annotations

import platform

import pandas as pd
import streamlit as st
import torch
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import (
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.services.artifact_service import inspect_system_artifacts
from dashboard.services.dataset_service import load_dataset_metadata
from dashboard.services.model_service import is_cuda_usable
from dashboard.services.research_service import load_research_findings

from trafficguard.utils.config import load_config


def render() -> None:
    """Render Page 8 — System Information."""
    render_page_header(
        title="System Information & Reproducibility Verification",
        subtitle="Runtime software metadata, cryptographic protocol fingerprints, artifact inventory, and integrity audit",
        badge_text="Scientific Integrity Audited",
    )

    audit = inspect_system_artifacts()
    fp = audit["fingerprints"]
    cuda_ok = is_cuda_usable()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU-Only / CUDA Unavailable"
    cfg = load_config()

    render_kpi_row(
        [
            {
                "label": "Python Runtime",
                "value": platform.python_version(),
                "delta": platform.system(),
            },
            {
                "label": "PyTorch Build",
                "value": str(torch.__version__),
                "delta": f"CUDA {torch.version.cuda or 'None'}",
            },
            {
                "label": "Interactive Device Default",
                "value": "cpu",
                "delta": f"GPU Detected: {gpu_name}",
            },
            {
                "label": "D7 Integrity Checks",
                "value": f"{fp['d7_checks_passed']} / {fp['d7_checks_total']}",
                "delta": "Passed" if fp["d7_verification_passed"] else "Verify Needed",
            },
        ]
    )

    render_section_header("1. Cryptographic Fingerprints & Protocol Locks")
    fp_rows = [
        {
            "Verification Check": "Raw Dataset SHA-256 Match",
            "Status": "VERIFIED" if fp["raw_dataset_sha256_match"] else "MISSING/MISMATCH",
            "Fingerprint / Digest": fp["raw_dataset_sha256_observed"] or "unavailable",
        },
        {
            "Verification Check": "D3 Leakage-Safe Preprocessing Fingerprint",
            "Status": "VERIFIED" if fp["preprocessing_fingerprint"] else "MISSING",
            "Fingerprint / Digest": fp["preprocessing_fingerprint"] or "unavailable",
        },
        {
            "Verification Check": "D6 Shared Validation Protocol Fingerprint",
            "Status": "VERIFIED" if fp["validation_protocol_fingerprint"] else "MISSING",
            "Fingerprint / Digest": fp["validation_protocol_fingerprint"] or "unavailable",
        },
        {
            "Verification Check": "D7 Protocol Lock Match (D3 + D6)",
            "Status": "VERIFIED" if fp["protocol_lock_matches"] else "MISMATCH/MISSING",
            "Fingerprint / Digest": "experiment_protocol_lock.json",
        },
    ]
    render_formatted_table(pd.DataFrame(fp_rows))

    render_section_header("2. Artifact Availability & Diagnostics")
    st.markdown(
        f"- **Production Neural Checkpoints:** `{audit['counts']['production_neural_checkpoints']}` / 36  \n"
        f"- **Production XGBoost Models:** `{audit['counts']['production_xgboost_baselines']}` / 6  \n"
        f"- **Saved D7 Prediction Archives:** `{audit['counts']['saved_run_prediction_archives']}` / 44  \n"
        f"- **Registered Evaluation Scenarios:** `{audit['counts']['registered_scenarios']}` / 21"
    )
    stat_rows = [
        {
            "Artifact": s.name,
            "Relative Path": s.path,
            "Status": "Available"
            if s.exists
            else ("Optional Missing" if s.optional else "REQUIRED MISSING"),
            "Used By": s.required_for,
            "Reproduction Command": s.repro_command,
        }
        for s in audit["statuses"]
    ]
    render_formatted_table(pd.DataFrame(stat_rows), height=400)

    render_section_header("3. Dataset Attribution, Configuration & Known Limitations")
    try:
        ds_meta = load_dataset_metadata()
        citation = ds_meta["raw_manifest"]["citation"]
    except Exception:
        citation = "Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B."

    st.markdown(
        f"""
        - **Dataset Source & Attribution:** {citation}
        - **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
        - **Known Limitations:**
          1. **Single Monitoring Station:** Models generalize to Minneapolis–St. Paul I-94 westbound traffic rather than spatial multi-sensor road graphs.
          2. **No Target-Time Future Weather/Holiday Leakage:** Extreme holiday mornings (`2018-07-04`, `2017-11-23`, `2018-01-01`) during sustained 12-hour outages trigger fallback toward non-holiday seasonal priors.
          3. **Overlapping Sliding Windows:** The `7,662` test windows advance at stride `1h`, so statistical comparisons strictly rely on 3-seed means/SDs (`ddof=1`), seed win counts, and stride-24 sensitivity slices rather than naive `N=7,662` p-values.
          4. **Unmatched Parameter Capacities:** `1D-CNN` (`~56k`), `CNN-LSTM` (`~28k`), and `LSTM` (`~21k`) reflect practical baseline capacities rather than capacity-equalized sweeps.
        """
    )

    with st.expander(
        "Central Training & Model Configuration (`configs/default.yaml`)", expanded=False
    ):
        st.json(
            {
                "forecasting": cfg["forecasting"],
                "splitting": cfg["splitting"],
                "training": cfg["training"],
                "models": {k: cfg["models"][k] for k in ("cnn", "lstm", "cnn_lstm")},
                "robustness_seed": cfg["robustness"]["evaluation_seed"],
            }
        )

    try:
        verif = load_research_findings()["verification"]
        with st.expander("Detailed 19-Point D7 Scientific Integrity Audit", expanded=False):
            st.json(verif)
    except Exception:
        pass

    render_section_header("4. Local Reproducibility Commands (Windows PowerShell)")
    st.code(
        "\n".join(
            [
                "# Verify environment and scientific integrity",
                ".\\.venv\\Scripts\\python.exe scripts\\verify_experiments.py",
                "",
                "# Run complete automated test suite & formatting checks",
                ".\\.venv\\Scripts\\python.exe -m pytest",
                ".\\.venv\\Scripts\\python.exe -m ruff check .",
                "",
                "# Launch interactive TrafficGuard application locally",
                ".\\.venv\\Scripts\\python.exe -m streamlit run dashboard\\app.py --server.address 127.0.0.1 --server.port 8501",
            ]
        ),
        language="powershell",
    )
