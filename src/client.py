from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        normalized = ts.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


class EvidenceStore:
    def __init__(self, evidence_dir: str | Path) -> None:
        self.base_dir = Path(evidence_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_log = self.base_dir / "predictions.jsonl"
        self.agent_events_log = self.base_dir / "agent_events.jsonl"
        self.agent_receipts_log = self.base_dir / "agent_receipts.jsonl"
        self.state_file = self.base_dir / "client_state.json"
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("accepted_predictions", {})
                    data.setdefault("accepted_evidence", {})
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        return {"accepted_predictions": {}, "accepted_evidence": {}}

    def _save_state(self) -> None:
        tmp_path = self.state_file.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self.state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, self.state_file)

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        with open(path, mode="a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()

    def record_prediction_attempt(
        self,
        roll_no: str,
        session_id: str,
        event_id: str,
        attempt_no: int,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        self._append_jsonl(
            self.predictions_log,
            {
                "timestamp_utc": utc_now_iso(),
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "attempt_no": attempt_no,
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            },
        )

    def record_agent_event(
        self,
        roll_no: str,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: dict[str, Any],
    ) -> None:
        self._append_jsonl(
            self.agent_events_log,
            {
                "timestamp_utc": utc_now_iso(),
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "action": action,
                "outcome": outcome,
                "model_version": model_version,
                "details": details,
            },
        )

    def record_evidence_receipt(
        self,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        self._append_jsonl(
            self.agent_receipts_log,
            {
                "timestamp_utc": utc_now_iso(),
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            },
        )

    def get_accepted_prediction(self, session_id: str, roll_no: str, event_id: str) -> dict[str, Any] | None:
        key = f"{session_id}::{roll_no}::{event_id}"
        return self.state["accepted_predictions"].get(key)

    def save_accepted_prediction(
        self, session_id: str, roll_no: str, event_id: str, payload: dict[str, Any], receipt: dict[str, Any]
    ) -> None:
        key = f"{session_id}::{roll_no}::{event_id}"
        self.state["accepted_predictions"][key] = {"payload": payload, "receipt": receipt}
        self._save_state()

    def get_accepted_evidence(self, session_id: str, roll_no: str, evidence_id: str) -> dict[str, Any] | None:
        key = f"{session_id}::{roll_no}::{evidence_id}"
        return self.state["accepted_evidence"].get(key)

    def save_accepted_evidence(
        self, session_id: str, roll_no: str, evidence_id: str, payload: dict[str, Any], receipt: dict[str, Any]
    ) -> None:
        key = f"{session_id}::{roll_no}::{evidence_id}"
        self.state["accepted_evidence"][key] = {"payload": payload, "receipt": receipt}
        self._save_state()


class MarketReplayClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        roll_no: str,
        session_id: str,
        store: EvidenceStore,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not base_url or not token or not session_id:
            raise ValueError("Replay mode requires MARKET_API_URL, MARKET_API_TOKEN, and SESSION_ID.")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.roll_no = roll_no
        self.session_id = session_id
        self.store = store
        self.timeout_seconds = timeout_seconds

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.token}"}
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def get_session(self) -> dict[str, Any]:
        url = f"{self.base_url}/v1/session"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(url, headers=self._headers(json_body=False))
            resp.raise_for_status()
            return resp.json()

    def get_bars(self, limit: int = 750) -> dict[str, Any]:
        bounded_limit = max(1, min(1500, int(limit)))
        url = f"{self.base_url}/v1/bars"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(url, params={"limit": bounded_limit}, headers=self._headers(json_body=False))
            resp.raise_for_status()
            return resp.json()

    def _compute_retry_sleep(self, resp: httpx.Response | None, attempt_no: int, deadline_ts: float | None) -> float | None:
        now = time.time()
        if deadline_ts is not None and now >= deadline_ts:
            return None

        wait_seconds = min(1.0 * (2 ** min(attempt_no - 1, 4)), 8.0)
        if resp is not None and resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    wait_seconds = max(0.1, float(retry_after))
                except ValueError:
                    pass

        if deadline_ts is not None:
            remaining = deadline_ts - now - 0.25
            if remaining <= 0:
                return None
            wait_seconds = min(wait_seconds, remaining)

        return max(0.05, wait_seconds)

    def submit_prediction(self, payload: dict[str, Any], deadline_utc: str | None = None) -> dict[str, Any]:
        event_id = str(payload["event_id"])
        existing = self.store.get_accepted_prediction(self.session_id, self.roll_no, event_id)
        if existing is not None:
            return {
                "accepted": True,
                "receipt": existing["receipt"],
                "http_status": 200,
                "from_cache": True,
            }

        self.store.record_prediction_attempt(
            roll_no=self.roll_no,
            session_id=self.session_id,
            event_id=event_id,
            attempt_no=0,
            payload=payload,
            http_status=None,
            receipt=None,
            error="staged_before_send",
        )

        deadline_ts = parse_utc_timestamp(deadline_utc)
        url = f"{self.base_url}/v1/predictions"
        attempt_no = 0

        while True:
            attempt_no += 1
            if deadline_ts is not None and time.time() >= deadline_ts:
                err = "deadline_exceeded_before_attempt"
                self.store.record_prediction_attempt(
                    self.roll_no, self.session_id, event_id, attempt_no, payload, None, None, err
                )
                return {"accepted": False, "receipt": None, "http_status": None, "error": err}

            resp: httpx.Response | None = None
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=self._headers(json_body=True), json=payload)

                status = resp.status_code
                body: dict[str, Any] | None = None
                try:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        body = parsed
                except ValueError:
                    body = None

                if status in (200, 201) and body is not None:
                    self.store.record_prediction_attempt(
                        self.roll_no, self.session_id, event_id, attempt_no, payload, status, body, None
                    )
                    self.store.save_accepted_prediction(self.session_id, self.roll_no, event_id, payload, body)
                    return {"accepted": True, "receipt": body, "http_status": status, "from_cache": False}

                if status in (401, 403, 409, 422):
                    err = f"non_retriable_http_{status}"
                    self.store.record_prediction_attempt(
                        self.roll_no, self.session_id, event_id, attempt_no, payload, status, body, err
                    )
                    return {"accepted": False, "receipt": body, "http_status": status, "error": err}

                if status in (429, 500, 502, 503, 504):
                    err = f"transient_http_{status}"
                    self.store.record_prediction_attempt(
                        self.roll_no, self.session_id, event_id, attempt_no, payload, status, body, err
                    )
                    sleep_for = self._compute_retry_sleep(resp, attempt_no, deadline_ts)
                    if sleep_for is None:
                        return {"accepted": False, "receipt": None, "http_status": status, "error": err}
                    time.sleep(sleep_for)
                    continue

                err = f"unexpected_http_{status}"
                self.store.record_prediction_attempt(
                    self.roll_no, self.session_id, event_id, attempt_no, payload, status, body, err
                )
                return {"accepted": False, "receipt": body, "http_status": status, "error": err}

            except httpx.HTTPError as exc:
                err = f"transport_error:{type(exc).__name__}"
                self.store.record_prediction_attempt(
                    self.roll_no, self.session_id, event_id, attempt_no, payload, None, None, err
                )
                sleep_for = self._compute_retry_sleep(None, attempt_no, deadline_ts)
                if sleep_for is None:
                    return {"accepted": False, "receipt": None, "http_status": None, "error": err}
                time.sleep(sleep_for)

    def submit_agent_event(self, payload: dict[str, Any], deadline_utc: str | None = None) -> dict[str, Any]:
        evidence_id = str(payload["evidence_id"])
        existing = self.store.get_accepted_evidence(self.session_id, self.roll_no, evidence_id)
        if existing is not None:
            return {
                "accepted": True,
                "receipt": existing["receipt"],
                "http_status": 200,
                "from_cache": True,
            }

        deadline_ts = parse_utc_timestamp(deadline_utc)
        url = f"{self.base_url}/v1/agent-events"
        attempt_no = 0

        while True:
            attempt_no += 1
            if deadline_ts is not None and time.time() >= deadline_ts:
                err = "evidence_deadline_exceeded"
                self.store.record_evidence_receipt(payload, None, None, err)
                return {"accepted": False, "receipt": None, "http_status": None, "error": err}

            resp: httpx.Response | None = None
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=self._headers(json_body=True), json=payload)

                status = resp.status_code
                body: dict[str, Any] | None = None
                try:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        body = parsed
                except ValueError:
                    body = None

                if status in (200, 201) and body is not None:
                    self.store.record_evidence_receipt(payload, status, body, None)
                    self.store.save_accepted_evidence(self.session_id, self.roll_no, evidence_id, payload, body)
                    return {"accepted": True, "receipt": body, "http_status": status, "from_cache": False}

                if status in (401, 403, 409, 413, 422):
                    err = f"non_retriable_http_{status}"
                    self.store.record_evidence_receipt(payload, status, body, err)
                    return {"accepted": False, "receipt": body, "http_status": status, "error": err}

                if status in (429, 500, 502, 503, 504):
                    err = f"transient_http_{status}"
                    self.store.record_evidence_receipt(payload, status, body, err)
                    sleep_for = self._compute_retry_sleep(resp, attempt_no, deadline_ts)
                    if sleep_for is None:
                        return {"accepted": False, "receipt": None, "http_status": status, "error": err}
                    time.sleep(sleep_for)
                    continue

                err = f"unexpected_http_{status}"
                self.store.record_evidence_receipt(payload, status, body, err)
                return {"accepted": False, "receipt": body, "http_status": status, "error": err}

            except httpx.HTTPError as exc:
                err = f"transport_error:{type(exc).__name__}"
                self.store.record_evidence_receipt(payload, None, None, err)
                sleep_for = self._compute_retry_sleep(None, attempt_no, deadline_ts)
                if sleep_for is None:
                    return {"accepted": False, "receipt": None, "http_status": None, "error": err}
                time.sleep(sleep_for)