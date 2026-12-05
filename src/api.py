from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse

from src.agent import NVDAIntelligenceAgent


def _build_agent_from_env() -> NVDAIntelligenceAgent:
    roll_no = os.getenv("ROLL_NO", "22I-1084")
    mode = os.getenv("DATA_MODE", "offline")
    session_id = os.getenv("SESSION_ID", "offline-session")
    data_csv = os.getenv("DATASET_PATH", "data/nvda.csv")
    evidence_dir = os.getenv("EVIDENCE_PATH", "evidence")
    manifest_path = os.getenv("MODEL_MANIFEST_PATH", "evidence/model_manifest.json")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///evidence/mlflow.db")
    poll_interval = float(os.getenv("POLL_INTERVAL_SECONDS", "30.0"))
    drift_threshold = float(os.getenv("DRIFT_THRESHOLD", "0.5"))
    confidence_margin = float(os.getenv("CONFIDENCE_MARGIN", "0.04"))

    return NVDAIntelligenceAgent(
        roll_no=roll_no,
        mode=mode,
        session_id=session_id,
        data_csv=data_csv,
        evidence_dir=evidence_dir,
        manifest_path=manifest_path,
        tracking_uri=tracking_uri,
        poll_interval_seconds=poll_interval,
        drift_threshold=drift_threshold,
        confidence_margin=confidence_margin,
    )


agent = _build_agent_from_env()


@asynccontextmanager
async def lifespan(_: FastAPI):
    agent.run_once()
    agent.start_background_loop()
    try:
        yield
    finally:
        agent.stop_background_loop()


app = FastAPI(title="NVDA Direction MLOps Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "roll_no": agent.roll_no,
        "mode": agent.mode,
    }


@app.get("/ready")
def ready() -> Response:
    has_model = agent.model is not None and agent.manifest is not None
    has_prediction = agent.latest_prediction is not None
    if has_model and has_prediction:
        return JSONResponse(
            status_code=200,
            content={
                "ready": True,
                "model_version": (agent.manifest or {}).get("model_version"),
                "latest_event_id": (agent.latest_prediction or {}).get("event_id"),
            },
        )
    return JSONResponse(
        status_code=503,
        content={
            "ready": False,
            "has_model": has_model,
            "has_prediction": has_prediction,
            "last_error": agent.last_error,
        },
    )


@app.get("/prediction/latest")
def prediction_latest() -> dict[str, Any]:
    if agent.latest_prediction is None:
        raise HTTPException(status_code=404, detail="No prediction available yet.")
    return agent.latest_prediction


@app.get("/agent/status")
def agent_status() -> dict[str, Any]:
    return agent.status_dict()


@app.get("/metrics")
def metrics() -> Response:
    status = agent.status_dict()
    model_ver = str(status.get("model_version") or "none").replace('"', "")
    mode_val = str(status.get("mode") or "offline").replace('"', "")
    loop_up = 1 if status.get("loop_running") else 0
    ready_val = 1 if (agent.model is not None and agent.latest_prediction is not None) else 0

    lines = [
        "# HELP nvda_agent_ready Whether the service has a loaded model and latest prediction.",
        "# TYPE nvda_agent_ready gauge",
        f'nvda_agent_ready{{roll_no="{agent.roll_no}",mode="{mode_val}",model_version="{model_ver}"}} {ready_val}',
        "# HELP nvda_agent_loop_running Whether the background worker thread is alive.",
        "# TYPE nvda_agent_loop_running gauge",
        f'nvda_agent_loop_running{{roll_no="{agent.roll_no}",mode="{mode_val}"}} {loop_up}',
        "# HELP nvda_agent_ticks_total Total completed agent ticks.",
        "# TYPE nvda_agent_ticks_total counter",
        f'nvda_agent_ticks_total{{roll_no="{agent.roll_no}",mode="{mode_val}"}} {status["ticks_completed"]}',
        "# HELP nvda_agent_retrains_total Total drift-triggered retrain evaluations.",
        "# TYPE nvda_agent_retrains_total counter",
        f'nvda_agent_retrains_total{{roll_no="{agent.roll_no}",mode="{mode_val}"}} {status["retrains_triggered"]}',
        "# HELP nvda_agent_abstentions_total Total abstentions due to low confidence or data gates.",
        "# TYPE nvda_agent_abstentions_total counter",
        f'nvda_agent_abstentions_total{{roll_no="{agent.roll_no}",mode="{mode_val}"}} {status["abstentions_count"]}',
        "# HELP nvda_agent_drift_score Latest max feature z-score drift metric.",
        "# TYPE nvda_agent_drift_score gauge",
        f'nvda_agent_drift_score{{roll_no="{agent.roll_no}",mode="{mode_val}"}} {status["last_drift_score"]}',
    ]
    body = "\n".join(lines) + "\n"
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api:app", host="0.0.0.0", port=port, reload=False)