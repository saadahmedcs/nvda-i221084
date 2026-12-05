from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def parse_iso_date(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    if pd.isna(parsed):
        parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None or pd.isna(value):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _is_non_negative_int(value: Any) -> bool:
    if isinstance(value, bool) or value is None or pd.isna(value):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0.0 and value.is_integer()
    text = str(value).strip()
    if not text:
        return False
    try:
        num = float(text)
    except ValueError:
        return False
    if not math.isfinite(num) or num < 0.0 or not num.is_integer():
        return False
    return True


def validate_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    valid_rows: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        reasons: list[str] = []
        iso_date = parse_iso_date(row.get("date"))
        if iso_date is None:
            reasons.append("invalid_date")

        prices: dict[str, float] = {}
        for col in ("open", "high", "low", "close"):
            raw_val = row.get(col)
            if not _is_finite_number(raw_val):
                reasons.append(f"invalid_{col}")
            else:
                val = float(raw_val)
                if val <= 0.0:
                    reasons.append(f"non_positive_{col}")
                prices[col] = val

        raw_vol = row.get("volume")
        vol_int: int | None = None
        if not _is_non_negative_int(raw_vol):
            reasons.append("invalid_volume")
        else:
            vol_int = int(float(str(raw_vol).strip()))

        if len(prices) == 4:
            o, h, l, c = prices["open"], prices["high"], prices["low"], prices["close"]
            if l > o or l > c:
                reasons.append("low_above_open_or_close")
            if h < o or h < c:
                reasons.append("high_below_open_or_close")
            if l > h:
                reasons.append("low_above_high")

        if reasons or iso_date is None or vol_int is None:
            invalid_records.append(
                {
                    "row_index": int(idx) if isinstance(idx, (int, float)) else str(idx),
                    "date": str(row.get("date")),
                    "reasons": reasons,
                }
            )
            continue

        valid_rows.append(
            {
                "date": iso_date,
                "open": prices["open"],
                "high": prices["high"],
                "low": prices["low"],
                "close": prices["close"],
                "volume": vol_int,
            }
        )

    if not valid_rows:
        clean_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        return clean_df, invalid_records

    clean_df = pd.DataFrame(valid_rows, columns=REQUIRED_COLUMNS)
    clean_df = clean_df.sort_values("date", ascending=True, kind="mergesort")

    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    dropped_dupes = before_dedup - len(clean_df)
    if dropped_dupes > 0:
        invalid_records.append(
            {
                "row_index": None,
                "date": None,
                "reasons": [f"duplicate_date_collapsed:{dropped_dupes}"],
            }
        )

    clean_df["volume"] = clean_df["volume"].astype("int64")
    return clean_df, invalid_records


def load_and_validate_nvda(input_csv: str | Path) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    raw_df = pd.read_csv(input_csv, dtype=str)
    if "Name" in raw_df.columns:
        raw_df = raw_df[raw_df["Name"].astype(str).str.strip() == "NVDA"].copy()
        raw_df = raw_df.drop(columns=["Name"])

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    clean_df, invalid_records = validate_bars(raw_df[REQUIRED_COLUMNS])
    bars_records = clean_df.to_dict(orient="records")
    snapshot_sha256 = canonical_sha256(bars_records)
    return clean_df, invalid_records, snapshot_sha256


def save_nvda_csv(input_csv: str | Path, output_csv: str | Path) -> dict[str, Any]:
    clean_df, invalid_records, snapshot_sha256 = load_and_validate_nvda(input_csv)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)
    return {
        "output_path": str(out_path),
        "valid_rows": len(clean_df),
        "invalid_count": len(invalid_records),
        "data_sha256": snapshot_sha256,
        "invalid_records": invalid_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter and validate NVDA OHLCV CSV.")
    parser.add_argument("--input", required=True, help="Path to raw CSV (e.g. raw/all_stocks_5yr.csv)")
    parser.add_argument("--output", default="data/nvda.csv", help="Output path (default: data/nvda.csv)")
    args = parser.parse_args()

    summary = save_nvda_csv(args.input, args.output)
    print(
        json.dumps(
            {
                "output_path": summary["output_path"],
                "valid_rows": summary["valid_rows"],
                "invalid_count": summary["invalid_count"],
                "data_sha256": summary["data_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()