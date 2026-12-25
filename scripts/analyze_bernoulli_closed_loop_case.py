#!/usr/bin/env python3
"""Measure objective signals and checkpoint changes on identical case prefixes."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer


MODELS = ("base", "teacher", "vanilla", "bernoulli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(path)
    return payload


def probability(log_probability: float) -> float:
    return min(1.0, max(0.0, math.exp(float(log_probability))))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    payloads = {model: load(args.scores / f"{model}.pt") for model in MODELS}
    trajectories = tuple(payloads["base"]["records"])
    if any(tuple(payloads[model]["records"]) != trajectories for model in MODELS):
        raise ValueError("Score files have different trajectory order")

    rows: list[dict[str, Any]] = []
    trajectory_metadata: dict[str, Any] = {}
    for trajectory in trajectories:
        records = {model: payloads[model]["records"][trajectory] for model in MODELS}
        tokens = [int(value) for value in records["base"]["response_tokens"]]
        if any([int(value) for value in records[model]["response_tokens"]] != tokens for model in MODELS):
            raise ValueError(f"Token mismatch: {trajectory}")
        trajectory_metadata[trajectory] = {
            "sample_index": records["base"]["sample_index"],
            "reward": records["base"]["reward"],
            "status": records["base"]["status"],
            "label": records["base"]["label"],
            "response_length": len(tokens),
        }
        for position, token_id in enumerate(tokens):
            logps = {
                model: float(records[model]["chosen_log_probs"][position]) for model in MODELS
            }
            probabilities = {model: probability(logps[model]) for model in MODELS}
            p_base = probabilities["base"]
            p_teacher = probabilities["teacher"]
            log_ratio = logps["teacher"] - logps["base"]
            vanilla_update = log_ratio * (1.0 - p_base)
            bernoulli_update = p_teacher - p_base
            left, right = max(0, position - 14), min(len(tokens), position + 15)
            row: dict[str, Any] = {
                "trajectory": trajectory,
                "position": position,
                "relative_position": (position + 0.5) / max(1, len(tokens)),
                "token_id": token_id,
                "token": tokenizer.decode([token_id], skip_special_tokens=False).replace("\n", "\\n"),
                "context": tokenizer.decode(tokens[left:right], skip_special_tokens=False).replace("\n", "\\n"),
                "is_special": int(token_id in special_ids),
                **{f"p_{model}": probabilities[model] for model in MODELS},
                "teacher_log_ratio_A": log_ratio,
                "vanilla_logit_update": vanilla_update,
                "bernoulli_logit_update": bernoulli_update,
                "vanilla_suppression_magnitude": max(0.0, -vanilla_update),
                "bernoulli_suppression_magnitude": max(0.0, -bernoulli_update),
                "suppression_ratio_bernoulli_over_vanilla": (
                    max(0.0, -bernoulli_update) / max(0.0, -vanilla_update)
                    if vanilla_update < 0.0 else None
                ),
                "delta_p_vanilla_from_base": probabilities["vanilla"] - p_base,
                "delta_p_bernoulli_from_base": probabilities["bernoulli"] - p_base,
                "vanilla_minus_bernoulli_probability": (
                    probabilities["vanilla"] - probabilities["bernoulli"]
                ),
            }
            rows.append(row)

    candidates = [
        row for row in rows
        if not row["is_special"]
        and row["p_base"] >= 0.9
        and row["p_teacher"] < row["p_base"]
        and row["p_vanilla"] >= 0.8
        and row["p_bernoulli"] < row["p_vanilla"]
    ]
    ranked = sorted(
        candidates,
        key=lambda row: (
            row["vanilla_minus_bernoulli_probability"],
            row["suppression_ratio_bernoulli_over_vanilla"] or 0.0,
        ),
        reverse=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "all_token_metrics.csv", rows)
    write_csv(args.output_dir / "ranked_closed_loop_candidates.csv", ranked[:500])
    summary = {
        "definitions": {
            "same_prefix": "Every model scores the exact same saved token sequence and prefix.",
            "vanilla_logit_update": "A * (1-p_base), where A=log(p_teacher)-log(p_base).",
            "bernoulli_logit_update": "p_teacher-p_base.",
            "checkpoint_probability_change": "p_trained(token|same prefix)-p_base(token|same prefix).",
        },
        "models": {model: payloads[model]["model_path"] for model in MODELS},
        "trajectories": trajectory_metadata,
        "num_ranked_candidates": len(candidates),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
