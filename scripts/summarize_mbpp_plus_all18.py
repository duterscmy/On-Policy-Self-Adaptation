#!/usr/bin/env python3
"""Aggregate 18 MBPP+ checkpoint summaries into CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


SETTINGS = ("q4", "q8", "q8d")
METHODS = ("vanilla", "sure", "power", "geometry", "bernoulli", "balanced")
DISPLAY = {
    "vanilla": "Vanilla OPD",
    "sure": "SuRe",
    "power": "PowerOPD (a=5)",
    "geometry": "Geometry-corrected OPD",
    "bernoulli": "Bernoulli OPD",
    "balanced": "Balanced Bernoulli OPD",
}


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    missing = []
    for setting in SETTINGS:
        for method in METHODS:
            path = args.result_root / setting / method / "summary.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "setting": setting,
                    "method": method,
                    "display_name": DISPLAY[method],
                    "avg_at_4": float(summary["avg_at_k"]),
                    "pass_at_4": float(summary["pass_at_k"]),
                    "correct_samples": int(summary["correct_samples"]),
                    "tasks_with_any_correct": int(summary["tasks_with_any_correct"]),
                    "dataset_hash": summary.get("dataset_hash"),
                }
            )
    if missing:
        raise RuntimeError("Missing summaries:\n" + "\n".join(missing))

    csv_path = args.result_root / "summary.csv"
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, csv_path)

    lines = ["# MBPP+ evaluation (4 samples per task)", ""]
    for setting in SETTINGS:
        lines.extend(
            [
                f"## {setting}",
                "",
                "| Method | Avg@4 | pass@4 | Correct samples | Tasks with any correct |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            if row["setting"] != setting:
                continue
            lines.append(
                f"| {row['display_name']} | {100 * row['avg_at_4']:.2f}% | "
                f"{100 * row['pass_at_4']:.2f}% | {row['correct_samples']}/1512 | "
                f"{row['tasks_with_any_correct']}/378 |"
            )
        lines.append("")
    atomic_write(args.result_root / "summary.md", "\n".join(lines))
    print(f"Wrote {csv_path} and {args.result_root / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
