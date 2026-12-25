#!/usr/bin/env python3
"""Build DeepSeek cross-teacher training-curve registries from existing logs."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


WORKSPACE = Path("/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa")
LOG_DIR = WORKSPACE / "logs"
NUMBER = r"([-+0-9.eE]+)"
EVAL_LINE_RE = re.compile(r"eval (\d+): \{(.*)\}")

SETTINGS = {
    "deepseek7b": {
        "output": WORKSPACE / "results/experiment_results_deepseek_to_deepseek7b.json",
        "student": "DeepSeek-R1-Distill-Qwen-1.5B",
        "teacher": "DeepSeek-R1-Distill-Qwen-7B",
        "runs": [
            ("vanilla", "Vanilla OPD", "deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16", None),
            ("sure", "SuRe", "deepseek-r1-distill-qwen1p5b-to-qwen7b-sure-a1-thinking-100-s1234-avg16", None),
            ("poweropd-a5", "PowerOPD (alpha=5)", "deepseek-r1-distill-qwen1p5b-to-qwen7b-power-a5-thinking-200-s1234-avg16", None),
            ("geometry", "Geometry-corrected OPD", "deepseek-r1-distill-qwen1p5b-to-qwen7b-geometry-thinking-100-s1234-avg16", None),
            ("bernoulli", "Bernoulli OPD", "deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16", None),
            ("balanced-bernoulli", "Balanced Bernoulli OPD", "deepseek-r1-distill-qwen1p5b-to-qwen7b-balanced-bernoulli-a0p5-b10-w5-thinking-200-s1234-avg16", None),
        ],
    },
    "skywork7b": {
        "output": WORKSPACE / "results/experiment_results_deepseek_to_skywork7b.json",
        "student": "DeepSeek-R1-Distill-Qwen-1.5B",
        "teacher": "Skywork-OR1-Math-7B",
        "runs": [
            ("vanilla", "Vanilla OPD", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-vanilla-thinking-200-s1234-avg16", "vanilla"),
            ("sure", "SuRe", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-sure-thinking-200-s1234-avg16", "sure"),
            ("poweropd-a5", "PowerOPD (alpha=5)", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-power-a5-thinking-200-s1234-avg16", "power-a5"),
            ("geometry", "Geometry-corrected OPD", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-geometry-thinking-200-s1234-avg16", "geometry"),
            ("bernoulli", "Bernoulli OPD", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-bernoulli-thinking-200-s1234-avg16", "bernoulli"),
            ("balanced-bernoulli", "Balanced Bernoulli OPD", "deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-balanced-thinking-200-s1234-avg16", "balanced"),
        ],
    },
}


def metric(payload: str, name: str) -> float | None:
    match = re.search(rf"['\"]{re.escape(name)}['\"]:\s*{NUMBER}", payload)
    return float(match.group(1)) if match else None


def dataset_record(payload: str, dataset: str) -> dict[str, Any] | None:
    avg = metric(payload, f"eval/{dataset}")
    if avg is None:
        return None
    passes = {
        int(k): float(value)
        for k, value in re.findall(rf"['\"]eval/{re.escape(dataset)}-pass@(\d+)['\"]:\s*{NUMBER}", payload)
    }
    k = max(passes, default=None)
    return {
        "avg_at_k": avg,
        "k": k,
        "pass_at_k": passes.get(k) if k is not None else None,
        "pass_rates": {str(key): value for key, value in sorted(passes.items())},
        "response_length_mean": metric(payload, f"eval/{dataset}/response_len/mean"),
        "response_length_median": metric(payload, f"eval/{dataset}/response_len/median"),
        "truncated_ratio": metric(payload, f"eval/{dataset}/truncated_ratio"),
    }


def job_number(path: Path) -> int:
    match = re.search(r"-(\d+)\.log$", path.name)
    return int(match.group(1)) if match else -1


def training_logs(output_name: str) -> list[Path]:
    pattern = re.compile(rf"{re.escape(output_name)}-\d+\.log$")
    return sorted(
        (path for path in LOG_DIR.glob(f"{output_name}-*.log") if pattern.fullmatch(path.name)),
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
                record = dataset_record(match.group(2), "aime")
                if record is None:
                    continue
                step = int(match.group(1))
                record.update({"step": step, "source_log": str(path)})
                by_step[step] = record
    return [by_step[step] for step in sorted(by_step)]


def parse_cli_config(paths: list[Path]) -> dict[str, Any]:
    config: dict[str, Any] = {}
    wanted = {
        "opd-loss-type": str,
        "opd-token-filter": str,
        "opd-power-alpha": float,
        "opd-sure-alpha": float,
        "opd-balance-alpha": float,
        "opd-balance-bins": int,
        "opd-balance-max-weight": float,
        "lr": float,
        "seed": int,
        "rollout-seed": int,
        "num-rollout": int,
        "eval-interval": int,
        "save-interval": int,
        "n-samples-per-eval-prompt": int,
        "eval-max-response-len": int,
    }
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "Running entrypoint" not in line or "python3 train.py" not in line:
                    continue
                for flag, converter in wanted.items():
                    match = re.search(rf"--{re.escape(flag)}\s+([^\s]+)", line)
                    if match:
                        config[flag.replace("-", "_")] = converter(match.group(1))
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


def checkpoint_eval(step: int, available: bool, eval_tag: str | None) -> dict[str, Any]:
    path = None
    if eval_tag is not None:
        matches = sorted(
            LOG_DIR.glob(
                f"eval-skywork-or1-math7b-{eval_tag}-best-step{step}-eval32768-base32-k32-rseed42-*.log"
            ),
            key=job_number,
        )
        path = matches[-1] if matches else None
    if path is None:
        return {
            "step": step,
            "checkpoint_available": available,
            "evaluation_status": "missing_not_run",
            "source_log": None,
            "datasets": {"aime24": None, "aime25": None, "hmmt25": None},
        }
    payload = last_eval_payload(path)
    datasets = (
        {name: dataset_record(payload, name) for name in ("aime24", "aime25", "hmmt25")}
        if payload is not None
        else {"aime24": None, "aime25": None, "hmmt25": None}
    )
    return {
        "step": step,
        "checkpoint_available": available,
        "evaluation_status": "complete" if payload is not None else "log_present_no_final_metrics",
        "source_log": str(path),
        "datasets": datasets,
    }


def curve_record(curve: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    return next((record for record in curve if record["step"] == step), None)


def build_experiment(run_id: str, display_name: str, output_name: str, eval_tag: str | None) -> dict[str, Any]:
    output_dir = WORKSPACE / "outputs" / output_name
    retention = json.loads((output_dir / "checkpoint_retention.json").read_text())
    paths = training_logs(output_name)
    curve = parse_curve(paths)
    best_step = int(retention["best_step"])
    last_step = int(retention["last_step"])
    available_steps = {
        int(path.name.removeprefix("iter_"))
        for path in output_dir.glob("iter_*")
        if path.is_dir() and path.name.removeprefix("iter_").isdigit()
    }
    best_eval = checkpoint_eval(best_step, best_step in available_steps, eval_tag)
    last_eval = best_eval if last_step == best_step else checkpoint_eval(last_step, last_step in available_steps, None)
    return {
        "id": run_id,
        "display_name": display_name,
        "output_dir": str(output_dir),
        "training_logs": [str(path) for path in paths],
        "config": parse_cli_config(paths),
        "aime24_curve_0_199": [record for record in curve if record["step"] <= 199],
        "aime24_curve_all": curve,
        "selection": {
            "metric": retention.get("metric", "eval/aime"),
            "best_step": best_step,
            "best_score": float(retention["best_score"]),
            "best_curve_record": curve_record(curve, best_step),
            "last_step": last_step,
            "last_curve_record": curve_record(curve, last_step),
            "retained_steps": retention.get("retained_steps", []),
        },
        "checkpoint_evaluations": {"best": best_eval, "last": last_eval},
    }


def main() -> None:
    for setting in SETTINGS.values():
        registry = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "workspace_root": str(WORKSPACE),
            "setting": {"student": setting["student"], "teacher": setting["teacher"]},
            "scope": "Production runs only; parsed from existing logs without rerunning evaluation.",
            "conventions": {
                "accuracy": "avg_at_k is mean correctness over k samples per problem",
                "selection": "selection uses checkpoint_retention.json over the full available curve",
                "compatibility_curve": "aime24_curve_0_199 matches the supplied Qwen-4B schema",
                "full_curve": "aime24_curve_all includes completed continuation evaluations beyond step 199",
                "missing": "null / missing_not_run means no existing evaluation record was found",
            },
            "experiments": [build_experiment(*run) for run in setting["runs"]],
        }
        output = setting["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(registry, indent=2) + "\n")
        print(f"wrote {output} ({len(registry['experiments'])} experiments)")


if __name__ == "__main__":
    main()
