# PLAN.md — NVDA Market Intelligence

## 1. Objective & Scope
Deliver a self-operating, CPU-only machine-learning prediction service for daily `NVDA` next-session close direction (`UP` = 1 if next valid `close > current valid `close`, else `DOWN` = 0; `probability_up` in `[0, 1]`, `direction = "UP"` if `probability_up > 0.5` else `"DOWN"`).
The system must run unattended for at least 7 days across two configuration-driven modes (`offline` and `replay`) without manual intervention, notebooks, GPUs, paid LLM keys, or external market-data lookups.

## 2. Architecture & Component Plan
- **Ingestion & Validation (`src/data.py`)**: Filter rows where `Name == "NVDA"`, drop `Name`, parse `DD/MM/YYYY` dates into ISO `YYYY-MM-DD`, sort ascending, enforce uniqueness/OHLCV rules, compute canonical SHA-256 hashes over sorted bar arrays, and store immutable raw snapshots alongside DVC-tracked snapshots.
- **Feature & Training Pipeline (`src/train.py`)**: Build past-only features up to session `t` (no future bars; final visible bar has no label). Train a scikit-learn `LogisticRegression` pipeline (`StandardScaler` + `LogisticRegression`) on CPU. Log parameters, out-of-sample metrics, data version/hash, and model artifact + SHA-256 to MLflow across initial and subsequent training runs. Update `model_manifest.json` only on promotion.
- **Operational Agent & Replay Loop (`src/agent.py`, `src/client.py`)**:
  - `offline` mode: reads local CSV only; never calls `MARKET_API_URL`.
  - `replay` mode: polls `GET /v1/session` using server `poll_seconds` (fallback `POLL_SECONDS`), fetches `GET /v1/bars?limit=...`, verifies `session_id`, `event_id`, and `as_of`, and handles `WAITING`, `OPEN`, `CLOSED`, and `FINISHED`.
  - Executes and logs `FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, and `ERROR`.
  - Persists payloads/receipts before network calls, handles `200`/`201`/`409` and transient `429` (`Retry-After`)/`503`/timeout retries before `deadline_utc`, and writes `predictions.jsonl`, `agent_events.jsonl`, and `agent_receipts.jsonl` under `EVIDENCE_PATH`.
- **REST API & Observability (`src/api.py`, `monitoring/`)**: Expose `/health`, `/ready`, `/prediction/latest`, `/metrics`, and `/agent/status` on port `8000`. Scrape via Prometheus, visualize in Grafana, and route drift/data-quality alerts through Alertmanager to Slack.
- **Testing & CI/CD (`tests/`, `.github/workflows/`)**: Maintain unit/integration tests for validation, leakage, prediction contracts, idempotency/duplicates, and model promotion/fallback; run `pytest` and container image builds in GitHub Actions.

## 3. Execution Schedule (3.5-Hour Sprint)
1. **Chunk 1 (0:00–0:30)**: Repo structure, `PLAN.md`, `DECISIONS.md`, `.env.example`, `NVDA` CSV loader/validator, canonical JSON SHA-256 helper.
2. **Chunk 2 (0:30–1:00)**: DVC snapshot versioning (2 snapshots), leakage-safe feature builder, MLflow training runs (>=2), promotion gate, and model manifest.
3. **Chunk 3 (1:00–1:40)**: `offline`/`replay` polling loop, agent state machine, drift/retrain/abstention logic, idempotent `/v1/predictions` and `/v1/agent-events` client, and JSONL persistence.
4. **Chunk 4 (1:40–2:10)**: FastAPI endpoints on port `8000` and required Prometheus metrics.
5. **Chunk 5 (2:10–2:40)**: `Dockerfile`, `compose.yaml` with persistent volumes, Prometheus/Grafana/Alertmanager configs, Slack webhook wiring, and `make test` / `make train` checks.
6. **Chunk 6 (2:40–3:10)**: `pytest` suite and GitHub Actions workflow for tests and versioned container image push.
7. **Chunk 7 (3:10–3:30)**: `submission.json`, `README.md`, `challenge.md` readiness, secret/leak audit, final commit, and SHA capture.

## 4. Plan Evolution Log
- **v1.0 (Initial)**: Established 7-chunk execution plan incorporating multi-ticker `Name` filtering, `DD/MM/YYYY` date normalization, 7+ day unattended stability, and mandatory operational/evidence contracts.