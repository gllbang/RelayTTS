#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pyarrow.parquet as pq


def validate(result_path: Path, dataset_path: Path, rows: int) -> list[str]:
    failures: list[str] = []
    expected_ids = pq.read_table(dataset_path, columns=["id"]).column("id").to_pylist()
    expected_ids = [str(value) for value in expected_ids[:rows]]
    records: list[dict] = []

    try:
        with result_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    failures.append(f"line {line_number}: invalid JSON: {error}")
                    continue
                if not isinstance(record, dict):
                    failures.append(f"line {line_number}: result is not an object")
                    continue
                records.append(record)
    except OSError as error:
        return [f"cannot read result: {error}"]

    if len(records) != rows:
        failures.append(f"rows {len(records)} != {rows}")
    actual_ids = [str(record.get("id")) for record in records]
    if len(set(actual_ids)) != len(actual_ids):
        failures.append("duplicate request IDs")
    if set(actual_ids) != set(expected_ids):
        failures.append("request IDs do not match the frozen dataset slice")

    for index, record in enumerate(records, start=1):
        wall = record.get("wall_clock_s")
        if not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall < 0:
            failures.append(f"line {index}: invalid wall_clock_s")
        if not isinstance(record.get("solutions"), dict):
            failures.append(f"line {index}: missing solutions object")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.rows <= 0:
        raise SystemExit("--rows must be positive")
    failures = validate(args.result, args.dataset, args.rows)
    if failures:
        raise SystemExit("\n".join(failures))
    if not args.quiet:
        print(json.dumps({"result": str(args.result), "rows": args.rows, "status": "valid"}))


if __name__ == "__main__":
    main()
