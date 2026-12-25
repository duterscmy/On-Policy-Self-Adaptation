#!/usr/bin/env python3
"""Collect DeepSeek/JustRL OPD AIME24 evaluations from Slime logs.

This script uses only the Python standard library so it is safe to run as a
lightweight log-processing task on the login node.  It never imports Slime,
PyTorch, or any GPU runtime package.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
EVAL_RE = re.compile(
    r"(?:\[(?P<timestamp>\d{4}-\d{2}-\d{2} [0-9:]+)\].*?)?"
    r"eval (?P<step>\d+): (?P<metrics>\{.*\})"
)

METHODS = {
    "vanilla_opd": {
        "display_name": "Vanilla OPD",
        "loss_type": "vanilla",
        "run_name": "deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234",
    },
    "geometry_corrected_opd": {
        "display_name": "Geometry-corrected OPD",
        "loss_type": "geometry_corrected",
        "run_name": "deepseek-r1-distill-opd-geometry-corrected-justrl-teacher-200-s1234",
    },
    "bernoulli_opd": {
        "display_name": "Bernoulli OPD",
        "loss_type": "bernoulli",
        "run_name": "deepseek-r1-distill-opd-bernoulli-justrl-teacher-200-s1234",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-data", type=Path)
    return parser.parse_args()


def extract_job_id(path: Path) -> int | None:
    match = re.search(r"-(\d+)\.log$", path.name)
    return int(match.group(1)) if match else None


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    pass_at_k = {}
    for k in (1, 2, 4, 8, 16, 32):
        key = f"eval/aime-pass@{k}"
        if key in metrics:
            pass_at_k[str(k)] = metrics[key]

    response_length = {}
    for stat in ("mean", "median", "min", "max"):
        key = f"eval/aime/response_len/{stat}"
        if key in metrics:
            response_length[stat] = metrics[key]

    record = {
        "accuracy": metrics["eval/aime"],
        "accuracy_percent": metrics["eval/aime"] * 100.0,
        "pass_at_k": pass_at_k,
        "response_length": response_length,
    }
    optional = {
        "repetition_fraction": "eval/aime/repetition_frac",
        "truncated_ratio": "eval/aime/truncated_ratio",
        "prefix_cache_hit_rate": "eval/aime/prefix_cache_hit_rate",
        "average_cached_tokens_per_sample": "eval/aime/avg_cached_tokens_per_sample",
    }
    for output_key, metric_key in optional.items():
        if metric_key in metrics:
            record[output_key] = metrics[metric_key]
    return record


def parse_log(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = ANSI_RE.sub("", raw_line)
            match = EVAL_RE.search(line)
            if not match:
                continue
            try:
                metrics = ast.literal_eval(match.group("metrics"))
            except (SyntaxError, ValueError):
                # A live log may end with a partially flushed line.
                continue
            if "eval/aime" not in metrics:
                continue
            record = {
                "step": int(match.group("step")),
                "timestamp": match.group("timestamp"),
                "source_log": path.name,
                "source_line": line_number,
                "slurm_job_id": extract_job_id(path),
            }
            record.update(compact_metrics(metrics))
            records.append(record)
    return records


def canonicalize(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return one latest record per step and preserve any repeated evaluations."""
    by_step: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        by_step.setdefault(record["step"], []).append(record)

    curve = []
    repeated = []
    for step, candidates in sorted(by_step.items()):
        candidates.sort(
            key=lambda item: (
                item.get("timestamp") or "",
                item.get("slurm_job_id") or -1,
                item.get("source_line") or -1,
            )
        )
        curve.append(candidates[-1])
        if len(candidates) > 1:
            repeated.append({"step": step, "observations": candidates})
    return curve, repeated


def summarize(curve: list[dict[str, Any]]) -> dict[str, Any]:
    if not curve:
        return {"num_evaluations": 0}
    best_value = max(point["accuracy"] for point in curve)
    best_points = [point for point in curve if point["accuracy"] == best_value]
    latest = curve[-1]
    return {
        "num_evaluations": len(curve),
        "first_step": curve[0]["step"],
        "last_step": latest["step"],
        "latest_accuracy": latest["accuracy"],
        "latest_accuracy_percent": latest["accuracy_percent"],
        "best_accuracy": best_value,
        "best_accuracy_percent": best_value * 100.0,
        "best_steps": [point["step"] for point in best_points],
    }


def main() -> None:
    args = parse_args()
    experiments = {}
    for method_id, method in METHODS.items():
        pattern = str(args.logs_dir / f"{method['run_name']}-*.log")
        paths = [Path(path) for path in sorted(glob.glob(pattern))]
        all_records = []
        source_files = []
        for path in paths:
            parsed = parse_log(path)
            all_records.extend(parsed)
            source_files.append(
                {
                    "path": str(path.resolve()),
                    "slurm_job_id": extract_job_id(path),
                    "evaluation_records": len(parsed),
                }
            )
        curve, repeated = canonicalize(all_records)
        experiments[method_id] = {
            **method,
            "token_filter": "all",
            "summary": summarize(curve),
            "evaluations": curve,
            "repeated_evaluations": repeated,
            "source_files": source_files,
        }

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Canonical AIME24 AVG@32 validation curves for the three DeepSeek-R1-Distill-Qwen-1.5B -> JustRL-DeepSeek-1.5B OPD experiments.",
        "snapshot_note": "Training jobs may still be active. Re-run the collector to append newly completed evaluations.",
        "model_pair": {
            "student": "DeepSeek-R1-Distill-Qwen-1.5B",
            "teacher": "JustRL-DeepSeek-1.5B",
        },
        "evaluation_config": {
            "dataset": "AIME24",
            "samples_per_prompt": 32,
            "metric": "AVG@32",
            "max_response_length": 32768,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": -1,
            "interval_steps": 20,
            "step_label_note": "Slime uses zero-based labels: step 19 is the evaluation after 20 optimizer updates.",
        },
        "experiments": experiments,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if args.plot_data:
        args.plot_data.parent.mkdir(parents=True, exist_ok=True)
        with args.plot_data.open("w", encoding="utf-8") as handle:
            handle.write("method\tstep\taccuracy_percent\n")
            for method_id, experiment in experiments.items():
                for point in experiment["evaluations"]:
                    handle.write(
                        f"{method_id}\t{point['step']}\t{point['accuracy_percent']:.10f}\n"
                    )

    for method_id, experiment in experiments.items():
        summary = experiment["summary"]
        print(
            f"{method_id}: {summary.get('num_evaluations', 0)} evaluations, "
            f"last={summary.get('last_step')}, "
            f"best={summary.get('best_accuracy_percent', float('nan')):.4f}% "
            f"at {summary.get('best_steps', [])}"
        )


if __name__ == "__main__":
    main()
