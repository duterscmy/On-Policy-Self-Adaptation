#!/usr/bin/env python3
"""Calibrate PowerOPD LR by matching Vanilla's one-step policy movement."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path
from typing import Any


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-log", type=Path, required=True)
    parser.add_argument("--power-log", type=Path, required=True)
    parser.add_argument("--matched-power-log", type=Path)
    parser.add_argument("--base-learning-rate", type=float, default=1e-6)
    parser.add_argument("--power-alpha", type=float, default=5.0)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-matched-learning-rate", action="store_true")
    return parser.parse_args()


def dict_after(line: str, marker: str) -> dict[str, float] | None:
    index = line.find(marker)
    if index < 0:
        return None
    start = line.find("{", index + len(marker))
    if start < 0:
        return None
    value = ast.literal_eval(line[start:])
    return {str(key): float(item) for key, item in value.items() if isinstance(item, (int, float))}


def parse_log(path: Path) -> dict[str, Any]:
    train = None
    update = None
    learning_rate = None
    loss_type = None
    power_alpha = None
    for raw_line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", raw_line)
        if "learning rate:" in line:
            learning_rate = float(line.rsplit(":", 1)[1].strip())
        if "OPD loss type:" in line:
            loss_type = line.rsplit(":", 1)[1].strip()
        if "OPD power alpha:" in line:
            power_alpha = float(line.rsplit(":", 1)[1].strip())
        if train is None and "step 0:" in line:
            train = dict_after(line, "step 0:")
        if update is None and "opd_update 0:" in line:
            update = dict_after(line, "opd_update 0:")
    if train is None or update is None:
        raise ValueError(f"{path}: missing step-0 train or OPD update metrics")
    return {
        "path": str(path),
        "learning_rate": learning_rate,
        "loss_type": loss_type,
        "power_alpha": power_alpha,
        "train": train,
        "update": update,
    }


def assert_same_batch(runs: list[dict[str, Any]]) -> dict[str, float]:
    keys = [
        "opd_update/all/student_prob_pre_mean",
        "opd_update/all/teacher_prob_mean",
        "opd_update/all/advantage_mean",
        "opd_update/all/advantage_abs_mean",
    ] + [f"opd_update/pS_bin_{index}/token_fraction" for index in range(10)]
    differences = {}
    for key in keys:
        values = [run["update"][key] for run in runs]
        difference = max(values) - min(values)
        differences[key] = difference
        if difference > 5e-6:
            raise ValueError(f"frozen-batch precondition failed for {key}: {values}")
    return differences


def compact(run: dict[str, Any], clip_grad: float) -> dict[str, Any]:
    raw_grad = run["train"]["train/grad_norm"]
    update = run["update"]
    return {
        "path": run["path"],
        "loss_type": run["loss_type"],
        "power_alpha": run["power_alpha"],
        "learning_rate": run["learning_rate"],
        "loss": run["train"]["train/loss"],
        "raw_full_parameter_gradient_l2": raw_grad,
        "post_clip_gradient_l2_upper_bound": min(raw_grad, clip_grad),
        "mean_abs_delta_logp": update["opd_update/all/delta_logp_abs_mean"],
        "mean_abs_delta_probability": update["opd_update/all/delta_prob_abs_mean"],
        "teacher_log_gap_reduction_mean": update[
            "opd_update/all/teacher_log_gap_reduction_mean"
        ],
        "teacher_probability_gap_reduction_mean": update[
            "opd_update/all/teacher_prob_gap_reduction_mean"
        ],
        "toward_teacher_fraction": update["opd_update/all/toward_teacher_fraction"],
        "direction_agreement_fraction": update[
            "opd_update/all/direction_agreement_fraction"
        ],
    }


def main() -> None:
    args = parse_args()
    vanilla = parse_log(args.vanilla_log)
    power = parse_log(args.power_log)
    runs = [vanilla, power]
    matched = parse_log(args.matched_power_log) if args.matched_power_log else None
    if matched:
        runs.append(matched)
    frozen_batch_differences = assert_same_batch(runs)

    vanilla_movement = vanilla["update"]["opd_update/all/delta_logp_abs_mean"]
    power_movement = power["update"]["opd_update/all/delta_logp_abs_mean"]
    if not math.isfinite(power_movement) or power_movement <= 0:
        raise ValueError(f"invalid PowerOPD one-step movement: {power_movement}")
    lr_multiplier = vanilla_movement / power_movement
    matched_learning_rate = args.base_learning_rate * lr_multiplier

    if args.print_matched_learning_rate:
        print(f"{matched_learning_rate:.12g}")
        return

    alpha_label = f"{args.power_alpha:g}".replace("-", "m").replace(".", "p")
    power_summary = compact(power, args.clip_grad)
    power_summary["power_alpha"] = args.power_alpha
    summary = {
        "design": (
            "same initial checkpoint, exact same frozen rollout tokens and teacher scores, "
            "one Adam update; LR is matched on all-token mean absolute delta log probability"
        ),
        "match_target": "opd_update/all/delta_logp_abs_mean",
        "base_learning_rate": args.base_learning_rate,
        "power_learning_rate_multiplier": lr_multiplier,
        "matched_power_learning_rate": matched_learning_rate,
        "clip_grad": args.clip_grad,
        "frozen_batch_maximum_metric_differences": frozen_batch_differences,
        "vanilla": compact(vanilla, args.clip_grad),
        f"power_alpha{alpha_label}_unmatched": power_summary,
    }
    if matched:
        matched_summary = compact(matched, args.clip_grad)
        matched_summary["power_alpha"] = args.power_alpha
        summary[f"power_alpha{alpha_label}_update_matched"] = matched_summary
        matched_movement = matched["update"]["opd_update/all/delta_logp_abs_mean"]
        summary["matched_relative_error"] = abs(matched_movement - vanilla_movement) / vanilla_movement

    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
