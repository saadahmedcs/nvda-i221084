# NVDA Market Intelligence

An automated, CPU-only MLOps service that predicts next-trading-session direction for NVIDIA (`NVDA`) daily OHLCV bars (`UP` if next valid `close > current valid `close`, else `DOWN`).

## Current Status (Chunk 1 Complete)

- **Ingestion & Normalization (`src/data.py`)**: Filters multi-ticker raw CSV inputs (`Name == "NVDA"`), strips the `Name` column, converts `DD/MM/YYYY` dates into ISO `YYYY-MM-DD`, sorts chronologically, deduplicates dates, validates OHLCV invariants (`low <= open,close <= high`, positive finite prices, non-negative integer volume), and computes canonical JSON SHA-256 snapshot hashes.
- **Planning & Architecture Docs**: Initial implementation roadmap in `PLAN.md` and design/policy rationale in `DECISIONS.md`.
- **Environment & Repo Hygiene**: `.gitignore` and `.env.example` configured to keep secrets, raw datasets, and runtime artifacts out of version control.

## Repository Structure

```text
.
├── data/
│   └── nvda.csv          # Normalized, validated NVDA daily OHLCV dataset
├── evidence/             # Persistent runtime logs, receipts, manifests & snapshots
├── monitoring/           # Prometheus, Grafana & Alertmanager configurations (upcoming)
├── src/
│   └── data.py           # NVDA filtering, date normalization, OHLCV validation & SHA-256
├── tests/                # Automated pytest suite (upcoming)
├── .env.example          # Environment variable template (no secrets)
├── .gitignore            # Excludes .env, raw CSVs, caches & runtime logs
├── DECISIONS.md          # Model, drift, promotion & operational design decisions
├── PLAN.md               # Sprint breakdown & plan evolution log
└── README.md             # Project overview, setup & usage
```
## Quickstart (Current)

### 1. Environment Setup
Copy .env.example to .env and populate your institutional roll number and paths:

```Bash
cp .env.example .env
```

Install dependencies:

```Bash
pip install --prefer-binary -r reqs.txt
```

### 2. Normalize & Validate Dataset
Run the data ingestion pipeline against the raw multi-ticker CSV to generate data/nvda.csv and print the canonical snapshot SHA-256:

```Bash
python -m src.data --input raw/all_stocks_5yr.csv --output data/nvda.csv
```

## Architecture Overview (Target System)
**Data Pipeline (src/data.py + DVC):** Produces validated YYYY-MM-DD OHLCV snapshots with deterministic canonical JSON SHA-256 hashes and DVC-tracked dataset versions.

**Training & Registry (src/train.py + MLflow):** Trains a past-only StandardScaler + LogisticRegression classifier on CPU, logs parameters/metrics/artifacts to MLflow, enforces a fixed promotion gate, and writes evidence/model_manifest.json.

**Operational Agent & Replay Listener (src/agent.py, src/client.py):** Operates in offline (local CSV only) or replay (authenticated polling against MARKET_API_URL) mode, persisting idempotent prediction and evidence receipts across restarts.

**REST API & Observability (src/api.py + monitoring/):** Serves /health, /ready, /prediction/latest, /metrics, and /agent/status on port 8000, scraped by Prometheus, visualized in Grafana, and routed to Slack via Alertmanager.

## Commercial & Operational Limitations
Research Signal Only: Outputs directional probabilities for simulated equity research workflows; does not execute orders or constitute investment advice.

No Guarantee of Future Returns: Daily equity returns exhibit low signal-to-noise ratios and non-stationary regime shifts; historical out-of-sample performance does not guarantee future accuracy.

Data & Regime Sensitivity: Predictions depend on timely, valid end-of-day OHLCV bars; malformed inputs or severe distribution/performance drift trigger abstention (ABSTAINED) or automated retraining rather than fabricated estimates.