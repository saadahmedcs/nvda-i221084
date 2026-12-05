from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.client import EvidenceStore, MarketReplayClient
from src.data import canonical_sha256, load_and_validate_nvda, validate_bars
from src.features import build_causal_dataset, build_latest_feature_row
from src.train import sha256_file, train_and_evaluate

REQUIRED_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_records(bars: Any) -> list[dict[str, Any]]:
    if bars is None:
        return []
    if isinstance(bars, pd.DataFrame):
        if bars.empty:
            return []
        return bars.to_dict(orient="records")
    if isinstance(bars, list):
        return [dict(item) for item in bars if isinstance(item, dict)]
    return []


def _to_dataframe(bars: Any) -> pd.DataFrame:
    if isinstance(bars, pd.DataFrame):
        return bars
    records = _to_records(bars)
    if not records:
        return pd.DataFrame(columns=REQUIRED_BAR_COLUMNS)
    return pd.DataFrame(records)


class NVDAIntelligenceAgent:
    def __init__(
        self,
        roll_no: str,
        mode: str = "offline",
        session_id: str = "offline-session",
        data_csv: str | Path = "data/nvda.csv",
        evidence_dir: str | Path = "evidence",
        manifest_path: str | Path = "evidence/model_manifest.json",
        tracking_uri: str = "sqlite:///evidence/mlflow.db",
        poll_interval_seconds: float = 15.0,
        drift_threshold: float = 0.5,
        confidence_margin: float = 0.04,
        api_url: str | None = None,
        api_token: str | None = None,
    ) -> None:
        self.roll_no = roll_no.strip()
        self.mode = mode.strip().lower()
        self.session_id = session_id.strip()
        self.data_csv = Path(data_csv)
        self.evidence_dir = Path(evidence_dir)
        self.manifest_path = Path(manifest_path)
        self.tracking_uri = tracking_uri
        self.poll_interval_seconds = max(1.0, float(poll_interval_seconds))
        self.drift_threshold = float(drift_threshold)
        self.confidence_margin = float(confidence_margin)

        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.store = EvidenceStore(self.evidence_dir)
        self.client: MarketReplayClient | None = None
        if self.mode == "replay":
            self.client = MarketReplayClient(
                base_url=api_url or os.getenv("MARKET_API_URL", ""),
                token=api_token or os.getenv("MARKET_API_TOKEN", ""),
                roll_no=self.roll_no,
                session_id=self.session_id,
                store=self.store,
            )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.manifest: dict[str, Any] | None = None
        self.model: Any = None
        self.latest_prediction: dict[str, Any] | None = None
        self.last_error: str | None = None
        self.last_tick_utc: str | None = None
        self.last_drift_score: float = 0.0
        self.last_bar_date: str | None = None
        self.ticks_completed: int = 0
        self.retrains_triggered: int = 0
        self.abstentions_count: int = 0

        self._reload_model_and_manifest()
        self._restore_latest_prediction()

    def _reload_model_and_manifest(self) -> None:
        if not self.manifest_path.exists():
            self.manifest = None
            self.model = None
            return

        manifest_data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        model_raw = manifest_data.get("active_model_path") or manifest_data.get("model_path") or ""
        model_file = Path(model_raw)
        if not model_file.exists():
            fallback = Path("evidence/models/active_model.joblib")
            if fallback.exists():
                model_file = fallback
            else:
                raise FileNotFoundError(f"Active model file not found: {model_file}")

        expected_sha = (
            manifest_data.get("active_model_sha256")
            or manifest_data.get("model_sha256")
        )
        actual_sha = sha256_file(model_file)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Model SHA-256 mismatch on {model_file}")

        self.model = joblib.load(model_file)
        self.manifest = manifest_data

    def _restore_latest_prediction(self) -> None:
        pred_log = self.store.predictions_log
        if not pred_log.exists():
            return
        last_payload: dict[str, Any] | None = None
        with open(pred_log, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    payload = rec.get("payload")
                    if isinstance(payload, dict) and "event_id" in payload:
                        last_payload = payload
                except json.JSONDecodeError:
                    continue
        if last_payload is not None:
            self.latest_prediction = last_payload

    def _compute_drift_score(self, valid_bars: list[dict[str, Any]]) -> float:
        X, _, _ = build_causal_dataset(valid_bars, min_history=20)
        if len(X) < 30:
            return 0.0
        arr = np.asarray(X, dtype=float)
        baseline = arr[:-10]
        recent = arr[-10:]
        base_mean = np.mean(baseline, axis=0)
        base_std = np.std(baseline, axis=0)
        base_std = np.where(base_std < 1e-8, 1e-8, base_std)
        recent_mean = np.mean(recent, axis=0)
        z_scores = np.abs((recent_mean - base_mean) / base_std)
        score = float(np.max(z_scores))
        return score if math.isfinite(score) else 0.0

    def _fetch_raw_bars(self) -> tuple[Any, str | None]:
        if self.mode == "offline":
            if not self.data_csv.exists():
                raise FileNotFoundError(f"Offline CSV missing: {self.data_csv}")
            bars_df, _, data_sha = load_and_validate_nvda(self.data_csv)
            return bars_df, data_sha

        if self.mode == "replay" and self.client is not None:
            resp = self.client.get_bars(limit=750)
            raw_bars = resp.get("bars") if isinstance(resp, dict) else None
            if not isinstance(raw_bars, list):
                raise ValueError("Replay /v1/bars response missing 'bars' list.")
            return raw_bars, None

        raise ValueError(f"Unsupported mode: {self.mode}")

    def _make_event_id(self, bar_date: str, data_sha: str, model_version: str) -> str:
        raw = f"{self.session_id}|{self.roll_no}|{bar_date}|{data_sha}|{model_version}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _persist_working_snapshot(self, valid_bars: list[dict[str, Any]]) -> Path:
        snap_path = self.evidence_dir / "latest_validated_bars.csv"
        df = _to_dataframe(valid_bars)
        cols = [c for c in REQUIRED_BAR_COLUMNS if c in df.columns]
        df[cols].to_csv(snap_path, index=False)
        return snap_path

    def _maybe_retrain_on_drift(
        self, valid_bars: list[dict[str, Any]], session_id: str, event_id: str
    ) -> None:
        drift_score = self._compute_drift_score(valid_bars)
        self.last_drift_score = drift_score
        if drift_score <= self.drift_threshold or len(valid_bars) < 80:
            return

        snap_path = self._persist_working_snapshot(valid_bars)
        next_idx = self.retrains_triggered + 3
        candidate_version = f"nvda-v{next_idx}"
        try:
            train_result = train_and_evaluate(
                input_csv=snap_path,
                model_version=candidate_version,
                c_value=0.5,
                min_history=20,
                manifest_path=self.manifest_path,
                models_dir=self.evidence_dir / "models",
                tracking_uri=self.tracking_uri,
            )
            self.retrains_triggered += 1
            if train_result.get("promoted"):
                self._reload_model_and_manifest()
                action_name = "RETRAIN_PROMOTED"
                outcome = "promoted"
            else:
                action_name = "RETRAIN_REJECTED_FALLBACK"
                outcome = "kept_incumbent"

            self.store.record_agent_event(
                roll_no=self.roll_no,
                session_id=session_id,
                event_id=event_id,
                action=action_name,
                outcome=outcome,
                model_version=(self.manifest or {}).get("model_version"),
                details={
                    "drift_score": round(drift_score, 4),
                    "candidate_version": candidate_version,
                    "gate_reason": train_result.get("gate_reason"),
                },
            )
        except Exception as exc:
            self.store.record_agent_event(
                roll_no=self.roll_no,
                session_id=session_id,
                event_id=event_id,
                action="RETRAIN_ERROR_FALLBACK",
                outcome="kept_incumbent",
                model_version=(self.manifest or {}).get("model_version"),
                details={"drift_score": round(drift_score, 4), "error": str(exc)},
            )

    def _build_envelope(
        self,
        session_id: str,
        event_id: str,
        bar_date: str,
        direction: str,
        prob_up: float,
        data_sha: str,
        created_at_utc: str,
    ) -> dict[str, Any]:
        manifest = self.manifest or {}
        return {
            "roll_no": self.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "bar_date": bar_date,
            "direction": direction,
            "prob_up": round(prob_up, 6),
            "model_version": str(manifest.get("model_version", "unknown")),
            "model_sha256": str(manifest.get("model_sha256", "")),
            "data_sha256": data_sha,
            "created_at_utc": created_at_utc,
        }

    def run_once(self) -> dict[str, Any]:
        with self._lock:
            now_iso = utc_now_iso()
            self.last_tick_utc = now_iso
            session_id = self.session_id
            deadline_utc: str | None = None

            try:
                if self.mode == "replay" and self.client is not None:
                    sess = self.client.get_session()
                    if isinstance(sess, dict):
                        if sess.get("session_id"):
                            session_id = str(sess["session_id"])
                            self.client.session_id = session_id
                        deadline_utc = sess.get("deadline_utc") or sess.get("next_deadline_utc")

                raw_bars, explicit_sha = self._fetch_raw_bars()
                bars_df = _to_dataframe(raw_bars)
                valid_df, invalid_records = validate_bars(bars_df)
                valid_bars = _to_records(valid_df)

                if len(valid_bars) < 21:
                    self.abstentions_count += 1
                    self.last_error = "insufficient_valid_bars"
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=None,
                        action="ABSTAIN",
                        outcome="abstained",
                        model_version=(self.manifest or {}).get("model_version"),
                        details={
                            "reason": "insufficient_valid_bars",
                            "valid_count": len(valid_bars),
                            "invalid_count": len(invalid_records),
                        },
                    )
                    return {"status": "abstained", "reason": "insufficient_valid_bars"}

                latest_bar = valid_bars[-1]
                bar_date = str(latest_bar["date"])
                self.last_bar_date = bar_date
                data_sha = explicit_sha or canonical_sha256(valid_bars)

                if self.model is None or self.manifest is None:
                    self._reload_model_and_manifest()

                model_version = str((self.manifest or {}).get("model_version", "untrained"))
                event_id = self._make_event_id(bar_date, data_sha, model_version)

                self._maybe_retrain_on_drift(valid_bars, session_id=session_id, event_id=event_id)

                if self.model is None or self.manifest is None:
                    self.abstentions_count += 1
                    self.last_error = "missing_promoted_model"
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        action="ABSTAIN",
                        outcome="abstained",
                        model_version=None,
                        details={"reason": "missing_promoted_model", "bar_date": bar_date},
                    )
                    return {"status": "abstained", "reason": "missing_promoted_model"}

                feat_row = build_latest_feature_row(valid_bars, min_history=20)
                if feat_row is None or any(not math.isfinite(x) for x in feat_row):
                    self.abstentions_count += 1
                    self.last_error = "invalid_feature_vector"
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        action="ABSTAIN",
                        outcome="abstained",
                        model_version=self.manifest["model_version"],
                        details={"reason": "invalid_feature_vector", "bar_date": bar_date},
                    )
                    return {"status": "abstained", "reason": "invalid_feature_vector"}

                x_arr = np.asarray([feat_row], dtype=float)
                prob_up = float(self.model.predict_proba(x_arr)[0, 1])

                if abs(prob_up - 0.5) < self.confidence_margin:
                    self.abstentions_count += 1
                    self.last_error = None
                    envelope = self._build_envelope(
                        session_id=session_id,
                        event_id=event_id,
                        bar_date=bar_date,
                        direction="ABSTAINED",
                        prob_up=prob_up,
                        data_sha=data_sha,
                        created_at_utc=now_iso,
                    )
                    self.latest_prediction = envelope
                    self.store.record_prediction_attempt(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        attempt_no=0,
                        payload=envelope,
                        http_status=None,
                        receipt=None,
                        error="low_confidence_abstain",
                    )
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        action="ABSTAIN_LOW_CONFIDENCE",
                        outcome="abstained",
                        model_version=self.manifest["model_version"],
                        details={"prob_up": round(prob_up, 6), "bar_date": bar_date},
                    )
                    self.ticks_completed += 1
                    return {"status": "abstained", "envelope": envelope}

                direction = "UP" if prob_up >= 0.5 else "DOWN"
                envelope = self._build_envelope(
                    session_id=session_id,
                    event_id=event_id,
                    bar_date=bar_date,
                    direction=direction,
                    prob_up=prob_up,
                    data_sha=data_sha,
                    created_at_utc=now_iso,
                )
                self.latest_prediction = envelope
                self.last_error = None

                if self.mode == "replay" and self.client is not None:
                    send_res = self.client.submit_prediction(envelope, deadline_utc=deadline_utc)
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        action="PREDICT_AND_SUBMIT",
                        outcome="accepted" if send_res.get("accepted") else "send_failed",
                        model_version=self.manifest["model_version"],
                        details={
                            "direction": direction,
                            "prob_up": envelope["prob_up"],
                            "http_status": send_res.get("http_status"),
                            "from_cache": send_res.get("from_cache", False),
                        },
                    )
                else:
                    self.store.record_prediction_attempt(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        attempt_no=1,
                        payload=envelope,
                        http_status=200,
                        receipt={"mode": "offline", "event_id": event_id},
                        error=None,
                    )
                    self.store.record_agent_event(
                        roll_no=self.roll_no,
                        session_id=session_id,
                        event_id=event_id,
                        action="PREDICT_OFFLINE",
                        outcome="recorded",
                        model_version=self.manifest["model_version"],
                        details={"direction": direction, "prob_up": envelope["prob_up"]},
                    )

                self.ticks_completed += 1
                return {"status": "ok", "envelope": envelope}

            except Exception as exc:
                self.last_error = str(exc)
                self.store.record_agent_event(
                    roll_no=self.roll_no,
                    session_id=session_id,
                    event_id=None,
                    action="TICK_ERROR",
                    outcome="error",
                    model_version=(self.manifest or {}).get("model_version"),
                    details={"error": str(exc)},
                )
                return {"status": "error", "error": str(exc)}

    def start_background_loop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _worker() -> None:
            while not self._stop_event.is_set():
                self.run_once()
                self._stop_event.wait(self.poll_interval_seconds)

        self._thread = threading.Thread(target=_worker, name="nvda-agent-loop", daemon=True)
        self._thread.start()

    def stop_background_loop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def status_dict(self) -> dict[str, Any]:
        return {
            "roll_no": self.roll_no,
            "mode": self.mode,
            "session_id": self.session_id,
            "model_version": (self.manifest or {}).get("model_version"),
            "last_bar_date": self.last_bar_date,
            "last_tick_utc": self.last_tick_utc,
            "last_drift_score": round(self.last_drift_score, 4),
            "ticks_completed": self.ticks_completed,
            "retrains_triggered": self.retrains_triggered,
            "abstentions_count": self.abstentions_count,
            "last_error": self.last_error,
            "loop_running": bool(self._thread and self._thread.is_alive()),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NVDA intelligence agent.")
    parser.add_argument("--roll-no", default=os.getenv("ROLL_NO", "22I-1084"))
    parser.add_argument("--mode", default=os.getenv("DATA_MODE", "offline"), choices=["offline", "replay"])
    parser.add_argument("--session-id", default=os.getenv("SESSION_ID", "offline-session"))
    parser.add_argument("--data-csv", default=os.getenv("DATASET_PATH", "data/nvda.csv"))
    parser.add_argument("--evidence-dir", default=os.getenv("EVIDENCE_PATH", "evidence"))
    parser.add_argument("--manifest", default=os.getenv("MODEL_MANIFEST_PATH", "evidence/model_manifest.json"))
    parser.add_argument("--once", action="store_true", help="Run a single tick and exit.")
    args = parser.parse_args()

    agent = NVDAIntelligenceAgent(
        roll_no=args.roll_no,
        mode=args.mode,
        session_id=args.session_id,
        data_csv=args.data_csv,
        evidence_dir=args.evidence_dir,
        manifest_path=args.manifest,
    )

    if args.once:
        res = agent.run_once()
        print(json.dumps(res, indent=2))
        return

    agent.start_background_loop()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        agent.stop_background_loop()


if __name__ == "__main__":
    main()