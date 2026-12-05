from __future__ import annotations

import argparse
import csv
from pathlib import Path


def make_early_snapshot(source_csv: str | Path, dest_csv: str | Path, ratio: float = 0.8) -> int:
    with open(source_csv, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["date", "open", "high", "low", "close", "volume"]
        rows = list(reader)

    cutoff = max(1, int(len(rows) * ratio))
    early_rows = rows[:cutoff]

    out_path = Path(dest_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(early_rows)

    return len(early_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a second earlier NVDA snapshot for DVC.")
    parser.add_argument("--source", default="data/nvda.csv")
    parser.add_argument("--dest", default="data/nvda_early.csv")
    parser.add_argument("--ratio", type=float, default=0.8)
    args = parser.parse_args()

    count = make_early_snapshot(args.source, args.dest, args.ratio)
    print(f"Wrote {count} rows to {args.dest}")


if __name__ == "__main__":
    main()