#!/usr/bin/env python3
"""Build a durable OPSA/OPD experiment registry from completed log files.

This script never launches evaluation.  It only parses existing training logs,
checkpoint-retention metadata, and OOD evaluation logs.  Add a row to
``EXPERIMENTS`` for a new run, then rerun the script to refresh JSON and
Markdown outputs.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPERIMENTS = [
    ("opd-vanilla-r1", "Vanilla OPD (run 1)", "qwen3-1.7b-opd-vanilla-all-700-4b"),
    ("opd-vanilla-r2", "Vanilla OPD (run 2)", "qwen3-1.7b-opd-vanilla-all-700-4b-r2"),
    ("opd-gc-all", "Geometry-corrected OPD", "qwen3-1.7b-opd-gc-all-700-4b"),
    ("opd-gc-highconf", "Geometry-corrected OPD + pS>0.5", "qwen3-1.7b-opd-gc-highconf-700-4b"),
    ("opd-vanilla-highconf", "Vanilla OPD + pS>0.5", "qwen3-1.7b-opd-vanilla-highconf-200-s1234-diag"),
    ("opd-bernoulli", "Bernoulli OPD (seed 1234)", "qwen3-1.7b-opd-bernoulli-all-700-4b"),
    ("opd-weighted-a0p5", "Weighted OPD (alpha=0.5)", "qwen3-1.7b-opd-weighted-a0p5-700-4b"),
    ("opd-bernoulli-s5678", "Bernoulli OPD (seed 5678)", "qwen3-1.7b-opd-bernoulli-all-200-s5678"),
    ("opd-bernoulli-clip01", "Clipped Bernoulli OPD (clip=0.1)", "qwen3-1.7b-opd-bernoulli-clip0p1-200-s1234"),
    ("opd-power-a0p5", "Power-log OPD (alpha=0.5)", "qwen3-1.7b-opd-power-a0p5-200-s1234"),
    ("opd-power-a2", "Power-log OPD (alpha=2)", "qwen3-1.7b-opd-power-a2-200-s1234"),
]

EVAL_LINE_RE = re.compile(r"eval (\d+): \{(.*)\}")
NUMBER = r"([-+0-9.eE]+)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path("/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa"),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def metric(payload: str, name: str) -> float | None:
    match = re.search(rf"['\"]{re.escape(name)}['\"]:\s*{NUMBER}", payload)
    return float(match.group(1)) if match else None


def pass_metrics(payload: str, dataset: str) -> dict[int, float]:
    pattern = re.compile(rf"['\"]eval/{re.escape(dataset)}-pass@(\d+)['\"]:\s*{NUMBER}")
    return {int(k): float(value) for k, value in pattern.findall(payload)}


def dataset_record(payload: str, dataset: str) -> dict[str, Any] | None:
    avg = metric(payload, f"eval/{dataset}")
    if avg is None:
        return None
    passes = pass_metrics(payload, dataset)
    sample_count = max(passes, default=None)
    return {
        "avg_at_k": avg,
        "k": sample_count,
        "pass_at_k": passes.get(sample_count) if sample_count is not None else None,
        "pass_rates": {str(k): value for k, value in sorted(passes.items())},
        "response_length_mean": metric(payload, f"eval/{dataset}/response_len/mean"),
        "response_length_median": metric(payload, f"eval/{dataset}/response_len/median"),
        "truncated_ratio": metric(payload, f"eval/{dataset}/truncated_ratio"),
    }


def job_number(path: Path) -> int:
    match = re.search(r"-(\d+)\.log$", path.name)
    return int(match.group(1)) if match else -1


def training_logs(log_dir: Path, output_name: str) -> list[Path]:
    exact_name = re.compile(rf"{re.escape(output_name)}-\d+\.log$")
    return sorted(
        (path for path in log_dir.glob(f"{output_name}-*.log") if exact_name.fullmatch(path.name)),
        key=job_number,
    )


def parse_curve(paths: list[Path]) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = EVAL_LINE_RE.search(line)
                if not match:
                    continue
                step = int(match.group(1))
                if not 0 <= step <= 199:
                    continue
                record = dataset_record(match.group(2), "aime")
                if record is None:
                    continue
                record.update({"step": step, "source_log": str(path)})
                by_step[step] = record
    return [by_step[step] for step in sorted(by_step)]


def parse_cli_config(paths: list[Path]) -> dict[str, Any]:
    config: dict[str, Any] = {}
    wanted = {
        "opd-loss-type": str,
        "opd-token-filter": str,
        "opd-high-conf-threshold": float,
        "opd-geometry-alpha": float,
        "opd-power-alpha": float,
        "opd-bernoulli-clip": float,
        "lr": float,
        "seed": int,
        "rollout-seed": int,
        "num-rollout": int,
        "eval-interval": int,
        "save-interval": int,
        "n-samples-per-eval-prompt": int,
    }
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "Running entrypoint" not in line or "python3 train.py" not in line:
                    continue
                for flag, converter in wanted.items():
                    match = re.search(rf"--{re.escape(flag)}\s+([^\s]+)", line)
                    if match:
                        try:
                            config[flag.replace("-", "_")] = converter(match.group(1))
                        except ValueError:
                            config[flag.replace("-", "_")] = match.group(1)
                config["thinking"] = not bool(re.search(r"(?:^|\s)--disable-thinking(?:\s|$)", line))
    return config


def last_eval_payload(path: Path) -> str | None:
    payload = None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = EVAL_LINE_RE.search(line)
            if match:
                payload = match.group(2)
    return payload


def find_ood_log(log_dir: Path, run_id: str, step: int) -> Path | None:
    matches = sorted(log_dir.glob(f"ood-eval-{run_id}-step{step}-*.log"), key=job_number)
    return matches[-1] if matches else None


def checkpoint_eval(log_dir: Path, run_id: str, step: int, available: bool) -> dict[str, Any]:
    path = find_ood_log(log_dir, run_id, step)
    if path is None:
        return {
            "step": step,
            "checkpoint_available": available,
            "evaluation_status": "missing_not_run",
            "source_log": None,
            "datasets": {"aime24": None, "aime25": None, "hmmt25": None},
        }
    payload = last_eval_payload(path)
    if payload is None:
        status = "log_present_no_final_metrics"
        datasets = {"aime24": None, "aime25": None, "hmmt25": None}
    else:
        status = "complete"
        datasets = {
            "aime24": dataset_record(payload, "aime24"),
            "aime25": dataset_record(payload, "aime25"),
            "hmmt25": dataset_record(payload, "hmmt25"),
        }
    return {
        "step": step,
        "checkpoint_available": available,
        "evaluation_status": status,
        "source_log": str(path),
        "datasets": datasets,
    }


def curve_at_step(curve: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    return next((record for record in curve if record["step"] == step), None)


def build_experiment(workspace: Path, run_id: str, display_name: str, output_name: str) -> dict[str, Any]:
    output_dir = workspace / "outputs" / output_name
    log_dir = workspace / "logs"
    retention_path = output_dir / "checkpoint_retention.json"
    retention = json.loads(retention_path.read_text())
    paths = training_logs(log_dir, output_name)
    curve = parse_curve(paths)
    best_step = int(retention["best_step"])
    last_step = int(retention["last_step"])
    available_steps = {
        int(path.name.removeprefix("iter_"))
        for path in output_dir.glob("iter_*")
        if path.is_dir() and path.name.removeprefix("iter_").isdigit()
    }
    best_eval = checkpoint_eval(log_dir, run_id, best_step, best_step in available_steps)
    last_eval = best_eval if last_step == best_step else checkpoint_eval(
        log_dir, run_id, last_step, last_step in available_steps
    )
    return {
        "id": run_id,
        "display_name": display_name,
        "output_dir": str(output_dir),
        "training_logs": [str(path) for path in paths],
        "config": parse_cli_config(paths),
        "aime24_curve_0_199": curve,
        "selection": {
            "metric": retention.get("metric", "eval/aime"),
            "best_step": best_step,
            "best_score": float(retention["best_score"]),
            "best_curve_record": curve_at_step(curve, best_step),
            "last_step": last_step,
            "last_curve_record": curve_at_step(curve, last_step),
            "retained_steps": retention.get("retained_steps", []),
        },
        "checkpoint_evaluations": {
            "best": best_eval,
            "last": last_eval,
        },
    }


def percent(record: dict[str, Any] | None) -> str:
    if not record or record.get("avg_at_k") is None:
        return "—"
    return f"{100 * record['avg_at_k']:.2f}%"


def markdown(registry: dict[str, Any]) -> str:
    lines = [
        "# OPSA / OPD experiment results registry",
        "",
        "This file is generated from `experiment_results.json`. Accuracy columns are Avg@k. ",
        "AIME24 selects the best checkpoint; AIME25/HMMT25 are existing evaluations only.",
        "A dash means that checkpoint has not been evaluated on that benchmark.",
        "",
        "| experiment | seed | curve k | best step | best AIME24 | best AIME25 | best HMMT25 | last step | last AIME25 | last HMMT25 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for experiment in registry["experiments"]:
        config = experiment["config"]
        selection = experiment["selection"]
        best = experiment["checkpoint_evaluations"]["best"]["datasets"]
        last = experiment["checkpoint_evaluations"]["last"]["datasets"]
        best_curve = selection["best_curve_record"]
        curve_k = best_curve.get("k") if best_curve else None
        best_aime24 = best.get("aime24") or best_curve
        lines.append(
            "| " + " | ".join(
                [
                    experiment["display_name"],
                    str(config.get("seed", "—")),
                    str(curve_k or "—"),
                    str(selection["best_step"]),
                    percent(best_aime24),
                    percent(best.get("aime25")),
                    percent(best.get("hmmt25")),
                    str(selection["last_step"]),
                    percent(last.get("aime25")),
                    percent(last.get("hmmt25")),
                ]
            ) + " |"
        )
    lines += [
        "",
        "## Updating",
        "",
        "Add a new production run to `EXPERIMENTS` in `scripts/build_opsa_experiment_registry.py`, then run the builder on a compute node. The builder reads logs only; it never launches evaluation.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    experiments = [build_experiment(args.workspace_root, *item) for item in EXPERIMENTS]
    registry = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(args.workspace_root),
        "scope": "Non-smoke production runs with checkpoint_retention.json; no evaluation is rerun.",
        "conventions": {
            "accuracy": "avg_at_k is the mean correctness over k samples per problem",
            "selection": "best checkpoint maximizes the recorded AIME24 avg_at_k; later step wins ties",
            "missing": "null / missing_not_run means no existing evaluation record was found",
        },
        "experiments": experiments,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(registry, indent=2, sort_keys=False) + "\n")
    args.output_md.write_text(markdown(registry))
    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")
    print(f"experiments={len(experiments)}")


if __name__ == "__main__":
    main()
