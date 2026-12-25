#!/usr/bin/env python3
"""Export a Slime MBPP+ debug rollout to EvalPlus raw JSONL."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch


EXPECTED_TASKS = 378


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-task", type=int, default=4)
    args = parser.parse_args()

    payload = torch.load(args.rollout, map_location="cpu", weights_only=False)
    samples = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(samples, list):
        raise TypeError(f"Unsupported rollout payload in {args.rollout}")

    rows = []
    for sample in samples:
        metadata = sample.get("metadata") or {}
        task_id = metadata.get("task_id")
        if not task_id:
            raise RuntimeError("MBPP+ rollout sample is missing metadata.task_id")
        rows.append(
            {
                "task_id": task_id,
                "response": sample.get("response", ""),
                "sample_index": sample.get("index"),
                "status": sample.get("status"),
            }
        )

    counts = Counter(row["task_id"] for row in rows)
    if len(counts) != EXPECTED_TASKS or any(count != args.samples_per_task for count in counts.values()):
        raise RuntimeError(
            f"Expected {EXPECTED_TASKS} tasks x {args.samples_per_task}; "
            f"found tasks={len(counts)}, count_range={min(counts.values()) if counts else 0}.."
            f"{max(counts.values()) if counts else 0}"
        )
    atomic_write_jsonl(args.output, rows)
    print(f"Exported {len(rows)} responses -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
