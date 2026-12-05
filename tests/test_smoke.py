from fastapi.testclient import TestClient

from src.agent import NVDAIntelligenceAgent
from src.api import app
from src.data import load_and_validate_nvda


def test_nvda_data_loads():
    bars, _, sha = load_and_validate_nvda("data/nvda.csv")
    assert len(bars) > 100
    assert isinstance(sha, str) and len(sha) == 64


def test_agent_offline_once(tmp_path):
    agent = NVDAIntelligenceAgent(
        roll_no="22I-1084",
        mode="offline",
        session_id="pytest-session",
        data_csv="data/nvda.csv",
        evidence_dir=tmp_path / "evidence",
        manifest_path="evidence/model_manifest.json",
    )
    res = agent.run_once()
    assert res["status"] in ("ok", "abstained")


def test_api_endpoints():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code in (200, 503)
    assert client.get("/metrics").status_code == 200