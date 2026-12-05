# NVDA Stock Direction MLOps Pipeline (`22I-1084`)

End-to-end MLOps pipeline for next-bar NVDA stock direction prediction (`prob_up`), featuring data validation, leakage-safe feature engineering, MLflow experiment tracking and model promotion, an autonomous operational agent, Prometheus metrics, and a FastAPI inference service.

## Live Deployment

* **Base URL:** `https://nvda-mlops-i221084-production.up.railway.app`
* **Health Check:** `https://nvda-mlops-i221084-production.up.railway.app/health`
* **Readiness Check:** `https://nvda-mlops-i221084-production.up.railway.app/ready`
* **Latest Prediction:** `https://nvda-mlops-i221084-production.up.railway.app/prediction/latest`
* **Agent Status:** `https://nvda-mlops-i221084-production.up.railway.app/agent/status`
* **Prometheus Metrics:** `https://nvda-mlops-i221084-production.up.railway.app/metrics`

## Architecture & Repository Structure

* `src/data.py` — Dataset loading, schema/quality validation, and SHA-256 snapshot verification.
* `src/features.py` — Past-only rolling technical features and leakage-free target construction.
* `src/train.py` — Supervised model training (`nvda-v1` through promoted `nvda-v3`), MLflow logging, and manifest generation (`evidence/model_manifest.json`).
* `src/client.py` — Offline and live/replay market bar client with state persistence.
* `src/agent.py` — Operational AI agent (`NVDAIntelligenceAgent`) handling fetch, validation, inference, drift detection, retraining, fallback, and decision trace persistence.
* `src/api.py` — FastAPI REST service exposing health, readiness, latest prediction, agent status, and Prometheus metrics endpoints.
* `tests/` — Pytest suite verifying data validation, leakage prevention, prediction contracts, duplicate handling, and model promotion/fallback.
* `Dockerfile` & `.dockerignore` — Containerized runtime configuration for cloud deployment.

## REST API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Liveness check returning service status and roll number (`22I-1084`). |
| `/ready` | `GET` | Readiness check verifying active model manifest and dataset availability. |
| `/prediction/latest` | `GET` | Returns the latest NVDA bar prediction (`prob_up`, predicted direction, model version, and timestamp). |
| `/agent/status` | `GET` | Returns current operational agent state, last tick summary, drift status, and recent actions. |
| `/metrics` | `GET` | Exposes Prometheus-formatted operational, latency, drift, and prediction metrics. |

## Environment Variables

Configure via `.env` (see `.env.example`) or cloud service variables:

| Variable | Default / Example | Description |
| :--- | :--- | :--- |
| `ROLL_NO` | `22I-1084` | Student identifier included in service metadata and submissions. |
| `DATA_MODE` | `offline` | Data ingestion mode (`offline` or `replay`). |
| `DATASET_PATH` | `data/nvda.csv` | Path to the versioned NVDA OHLCV dataset. |
| `EVIDENCE_PATH` | `evidence` | Directory for model artifacts, manifests, traces, and MLflow DB. |
| `MODEL_MANIFEST_PATH` | `evidence/model_manifest.json` | Active promoted model manifest path. |
| `MLFLOW_TRACKING_URI` | `sqlite:///evidence/mlflow.db` | Local SQLite tracking backend for MLflow runs. |
| `SESSION_ID` | `offline-session` | Replay/evaluation session identifier. |
| `POLL_SECONDS` | `5` | Agent polling interval in seconds. |
| `BARS_LIMIT` | `750` | Maximum historical bars window fetched per cycle. |
| `MARKET_API_URL` | *(optional)* | External replay market API base URL (used when `DATA_MODE=replay`). |
| `MARKET_API_TOKEN` | *(optional)* | Bearer token for replay market API (never committed to Git). |
| `SLACK_WEBHOOK_URL` | *(optional)* | Alertmanager / agent alert webhook URL (never committed to Git). |

## Local Setup & Running

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Train and promote models (optional, pre-trained manifest included in `evidence/`):**
   ```bash
   python -m src.train
   ```

3. **Start the FastAPI service:**
   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 7860
   ```

4. **Run automated tests:**
   ```bash
   python -m pytest -q
   ```

## Docker Build & Run

```bash
docker build -t nvda-mlops-22i-1084 .
docker run -p 7860:7860 --env-file .env.example nvda-mlops-22i-1084
```