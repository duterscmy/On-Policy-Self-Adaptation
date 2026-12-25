#!/usr/bin/env python3
"""Bridge OPSA MBPP+ rollouts to the official EvalPlus evaluator."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import signal
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any


EXPECTED_TASKS = 378


class SanitizeTimeoutError(TimeoutError):
    pass


@contextmanager
def sanitize_time_limit(seconds: float):
    if seconds <= 0:
        yield
        return

    def handle_timeout(signum: int, frame: Any) -> None:
        raise SanitizeTimeoutError(f"EvalPlus sanitize exceeded {seconds:g}s")

    previous_handler = signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def export_manifest(output: Path, provenance: Path) -> None:
    from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash

    problems = get_mbpp_plus()
    if len(problems) != EXPECTED_TASKS:
        raise RuntimeError(f"Expected {EXPECTED_TASKS} MBPP+ tasks, found {len(problems)}")
    rows = [
        {
            "task_id": task_id,
            "prompt": problem["prompt"],
            "entry_point": problem["entry_point"],
        }
        for task_id, problem in problems.items()
    ]
    atomic_write_jsonl(output, rows)
    atomic_write_json(
        provenance,
        {
            "dataset": "EvalPlus MBPP+",
            "dataset_hash": get_mbpp_plus_hash(),
            "evalplus_version": importlib.metadata.version("evalplus"),
            "rows": len(rows),
        },
    )


def sanitize_samples(
    raw_path: Path, output: Path, samples_per_task: int, timeout_seconds: float
) -> None:
    from evalplus.data import get_mbpp_plus
    from evalplus.sanitize import sanitize

    problems = get_mbpp_plus()
    raw_rows = load_jsonl(raw_path)
    counts = Counter(row["task_id"] for row in raw_rows)
    expected_ids = set(problems)
    if set(counts) != expected_ids:
        missing = sorted(expected_ids - set(counts))
        extra = sorted(set(counts) - expected_ids)
        raise RuntimeError(f"Task-id mismatch: missing={missing[:10]}, extra={extra[:10]}")
    bad_counts = {task_id: count for task_id, count in counts.items() if count != samples_per_task}
    if bad_counts:
        raise RuntimeError(f"Expected {samples_per_task} samples per task; mismatches={bad_counts}")

    rows = []
    timed_out = 0
    for index, row in enumerate(raw_rows):
        task_id = row["task_id"]
        response = str(row["response"])
        try:
            with sanitize_time_limit(timeout_seconds):
                solution = sanitize(response, entrypoint=problems[task_id]["entry_point"])
        except SanitizeTimeoutError:
            timed_out += 1
            solution = response
            print(
                f"WARNING: sanitize timeout at row={index} task_id={task_id}; "
                "keeping the raw response so the evaluator marks invalid code as failed",
                flush=True,
            )
        rows.append(
            {
                "task_id": task_id,
                "solution": solution,
            }
        )
    atomic_write_jsonl(output, rows)
    print(f"Sanitized {len(rows)} samples with {timed_out} timeouts", flush=True)


def prime_cache() -> None:
    from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.evaluate import get_groundtruth

    problems = get_mbpp_plus()
    get_groundtruth(problems, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
    print(f"Primed EvalPlus ground-truth cache for {len(problems)} MBPP+ tasks", flush=True)


def summarize_results(result_path: Path, output: Path, samples_per_task: int) -> None:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    evaluations = payload.get("eval")
    if not isinstance(evaluations, dict) or len(evaluations) != EXPECTED_TASKS:
        raise RuntimeError(
            f"Expected results for {EXPECTED_TASKS} tasks, got "
            f"{len(evaluations) if isinstance(evaluations, dict) else type(evaluations).__name__}"
        )

    task_correct: dict[str, int] = {}
    for task_id, samples in evaluations.items():
        if len(samples) != samples_per_task:
            raise RuntimeError(f"{task_id}: expected {samples_per_task} results, found {len(samples)}")
        task_correct[task_id] = sum(
            sample.get("base_status") == "pass" and sample.get("plus_status") == "pass"
            for sample in samples
        )

    total_samples = EXPECTED_TASKS * samples_per_task
    total_correct = sum(task_correct.values())
    tasks_with_any = sum(correct > 0 for correct in task_correct.values())
    summary = {
        "dataset": "MBPP+",
        "tasks": EXPECTED_TASKS,
        "samples_per_task": samples_per_task,
        "total_samples": total_samples,
        "correct_samples": total_correct,
        "avg_at_k": total_correct / total_samples,
        "pass_at_k": tasks_with_any / EXPECTED_TASKS,
        "tasks_with_any_correct": tasks_with_any,
        "official_evalplus_pass_at_1": payload.get("pass_at_k", {}).get("plus", {}).get("pass@1"),
        "dataset_hash": payload.get("hash"),
    }
    atomic_write_json(output, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export-manifest")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--provenance", type=Path, required=True)

    sanitize_parser = subparsers.add_parser("sanitize")
    sanitize_parser.add_argument("--raw", type=Path, required=True)
    sanitize_parser.add_argument("--output", type=Path, required=True)
    sanitize_parser.add_argument("--samples-per-task", type=int, default=4)
    sanitize_parser.add_argument("--timeout-seconds", type=float, default=5.0)

    subparsers.add_parser("prime-cache")

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--results", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    summarize.add_argument("--samples-per-task", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "export-manifest":
        export_manifest(args.output, args.provenance)
    elif args.command == "sanitize":
        sanitize_samples(args.raw, args.output, args.samples_per_task, args.timeout_seconds)
    elif args.command == "prime-cache":
        prime_cache()
    elif args.command == "summarize":
        summarize_results(args.results, args.output, args.samples_per_task)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
