# DECISIONS.md — Architecture, Policy & Trade-Offs

## 1. Dataset Ingestion & Normalization
- **Filter `Name == "NVDA"` and drop `Name`**: The raw development CSV spans ~600k+ rows across multiple tickers (e.g., `AAL` in early rows) with an extra `Name` column. Filtering to `NVDA` before feature engineering or label creation prevents cross-ticker contamination, speeds up CPU runs, and matches the single-ticker contract.
- **Parse `DD/MM/YYYY` to ISO `YYYY-MM-DD`**: Source rows use `DD/MM/YYYY` formatting. Converting explicitly to `YYYY-MM-DD`, sorting ascending, and enforcing unique trading dates prevents string-sort bugs and date-format mismatches.
- **Preserve raw snapshots & reject malformed rows**: Any row with missing/NaN/infinite prices, `low > min(open, close)`, `high < max(open, close)`, `low <= 0`, or non-integer/negative `volume` is flagged as invalid. We never impute prices or fabricate bars; if the latest bar needed for prediction is invalid, we emit an `ABSTAIN` (`INVALID_DATA`) decision. Raw snapshots are archived immutably so later snapshot repairs never overwrite historical audit evidence.

## 2. Model Family & Leakage Prevention
- **Model choice**: `LogisticRegression` (with `StandardScaler` fit strictly inside each training fold/window) on past-only tabular features (e.g., 1d/5d/20d log returns, high-low range ratio, rolling return volatility, and volume relative to rolling mean).
  - *Why*: Fast on CPU without GPUs, deterministic, produces well-calibrated probabilities in `[0, 1]`, and avoids overfitting noisy daily equity returns.
- **No future leakage**: Features at session `t` use bars `<= t`; target `y_t` (`close_{t+1} > close_t`) is only defined when valid session `t+1` exists. The final visible bar in any snapshot has no target and is excluded from training labels.

## 3. Drift Detection & Retraining Policy
- **Drift checks**: On each event, run two-sample Kolmogorov-Smirnov (`KS`) tests comparing a recent window (e.g., last 20 valid sessions) against a reference baseline window on daily log returns and log/relative volume (`p < 0.01` on either triggers a data-drift signal). When matured next-day outcomes are available, also track rolling Brier score and accuracy over recent resolved predictions; degraded rolling Brier score above threshold triggers a performance-drift signal.
- **Retraining & blocked state**: Any new actionable drift/bias alert logs `DRIFT_CHECK` (`DETECTED`) and `RETRAIN_REQUESTED`. Retraining requires at least `N_MIN_TRAIN` (e.g., 120) valid labeled rows up to `as_of`. If fewer safe labeled rows exist, record a blocked retrain outcome in `agent_events.jsonl` and re-evaluate automatically on subsequent events once enough safe labeled rows accumulate.
- **Data-quality vs. drift separation**: Malformed bars increment validation failure metrics and trigger `ABSTAIN` (`INVALID_DATA`) rather than being treated as statistical drift.

## 4. Fixed Model Promotion & Fallback Rule
- **Promotion gate (fixed in code)**: A newly trained candidate model is promoted only if:
  1. It trains cleanly with valid artifact SHA-256 and MLflow run logging; and
  2. On chronological out-of-sample validation data (up to training cutoff), its Brier score is `<= incumbent_brier + 0.005` AND its accuracy is `>= incumbent_accuracy - 0.01` (or beats the historical base-rate baseline Brier score when no incumbent exists).
- **Rejection & fallback**: If a candidate fails any check or training errors, log `REJECT` (or `ERROR`) and `nvda_model_retrains_total{outcome="rejected"|"failed"}`, keep the incumbent model active in memory/manifest, and continue serving predictions (or abstain with `MODEL_UNAVAILABLE` only if no valid model is loaded).

## 5. Multi-Day (7+ Day) Reliability, Idempotency & Security
- **Crash-safe persistence**: Before calling `POST /v1/predictions` or `POST /v1/agent-events`, persist the exact JSON envelope and pending state to disk (`EVIDENCE_PATH`). On restart, reload pending items and accepted event receipts so an already-accepted `event_id` is never re-evaluated or conflicted.
- **Bounded logs & config-driven monitoring**: Append structured JSONL entries (`predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`) with explicit file flushes, and configure Prometheus, Grafana, and Alertmanager declaratively under `monitoring/` with named/bind volumes preserved across `docker compose down`.
- **Secret & boundary discipline**: Never commit `.env`, bearer tokens, or Slack webhook URLs; keep `offline` mode strictly isolated from `MARKET_API_URL`.

## 6. Key Risks & Mitigations
- **API/network blips or deadline pressure during replay**: Retry transient `429` (honoring `Retry-After`), `503`, and network errors within `deadline_utc`; never delay an on-time prediction for background evidence uploads.
- **Snapshot revisions**: Treat the latest snapshot as authoritative for covered dates while keeping prior raw snapshots and earlier valid history intact.