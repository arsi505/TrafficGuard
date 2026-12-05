# TrafficGuard Dataset Provenance & Storage Policy

## Primary Dataset

- **Dataset Name:** Metro Interstate Traffic Volume
- **Repository:** UCI Machine Learning Repository (Dataset ID: `492`)
- **Creator:** John Hogue (2019)
- **DOI:** `10.24432/C5X60B`
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Official Landing Page:** https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- **Official Archive URL:** https://archive.ics.uci.edu/static/public/492/metro%2Binterstate%2Btraffic%2Bvolume.zip
- **Original Filename:** `Metro_Interstate_Traffic_Volume.csv.gz`

### Attribution

> Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B.

---

## Geographic & Temporal Scope

- Measurements represent **hourly westbound Interstate 94 traffic volume** recorded by **Minnesota Department of Transportation (MnDOT) automatic traffic recorder station 301**, located midway between Minneapolis and Saint Paul, Minnesota.
- This is a **single-location corridor forecasting dataset**, not a multi-sensor or city-wide road-network dataset.
- Timestamps (`date_time`) are recorded in local Minnesota time (US Central Time, `America/Chicago`), which is subject to daylight saving time transitions.

---

## Directory Policy

- `data/raw/` — Immutable original downloaded archive and compressed CSV (`Metro_Interstate_Traffic_Volume.csv.gz`), plus tracked provenance manifest `data/raw/dataset_manifest.json`. Raw data binaries are gitignored and **must never be modified in place**.
- `data/interim/` — Reserved for Phase D3 intermediate cleaned views (gitignored).
- `data/processed/` — Reserved for Phase D3+ final chronological splits and feature tensors (gitignored).
