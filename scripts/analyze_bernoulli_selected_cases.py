#!/usr/bin/env python3
"""Build token-level mechanism tables for selected Base/Vanilla/Bernoulli cases."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoTokenizer


MODELS = ("base", "teacher", "vanilla", "bernoulli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def probability(value: float) -> float:
    if not math.isfinite(value):
        return float("nan")
    return min(1.0, max(0.0, math.exp(value)))


def load(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(path)
    return payload


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return statistics.fmean(finite) if finite else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    non_special = [row for row in rows if not row["is_special"]]
    high = [row for row in non_special if row["p_base"] >= 0.9]
    suppress = [row for row in high if row["p_teacher"] < row["p_base"] - 1e-6]
    output: dict[str, Any] = {
        "response_length": len(rows),
        "non_special_tokens": len(non_special),
        "base_high_confidence_tokens": len(high),
        "base_high_confidence_share": len(high) / len(non_special) if non_special else None,
        "base_high_confidence_teacher_suppression_tokens": len(suppress),
    }
    for model in ("vanilla", "bernoulli"):
        output[f"{model}_mean_chosen_probability"] = mean([row[f"p_{model}"] for row in non_special])
        output[f"{model}_mean_eos_probability"] = mean([row[f"eos_{model}"] for row in non_special[:-1]])
        output[f"{model}_high_conf_teacher_direction_agreement"] = (
            sum(row[f"p_{model}"] < row["p_base"] for row in suppress) / len(suppress)
            if suppress else None
        )
        output[f"{model}_high_conf_mean_suppression"] = mean(
            [row["p_base"] - row[f"p_{model}"] for row in suppress]
        )
        output[f"{model}_high_conf_mean_teacher_gap_reduction"] = mean(
            [
                abs(row["p_teacher"] - row["p_base"])
                - abs(row["p_teacher"] - row[f"p_{model}"])
                for row in suppress
            ]
        )
    output["bernoulli_eos_lower_than_vanilla_fraction"] = (
        sum(row["eos_bernoulli"] < row["eos_vanilla"] for row in non_special[:-1])
        / max(1, len(non_special) - 1)
    )
    output["mean_eos_probability_vanilla_minus_bernoulli"] = mean(
        [row["eos_vanilla"] - row["eos_bernoulli"] for row in non_special[:-1]]
    )
    return output


def ranked(
    rows: list[dict[str, Any]],
    category: str,
    predicate: Callable[[dict[str, Any]], bool],
    score: Callable[[dict[str, Any]], float],
    count: int = 40,
) -> list[dict[str, Any]]:
    selected = sorted((row for row in rows if predicate(row)), key=score, reverse=True)[:count]
    columns = (
        "trajectory", "position", "relative_position", "token_id", "token", "context",
        "p_base", "p_teacher", "p_vanilla", "p_bernoulli",
        "eos_base", "eos_teacher", "eos_vanilla", "eos_bernoulli",
    )
    return [
        {"category": category, "rank_score": score(row), **{key: row[key] for key in columns}}
        for row in selected
    ]


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    payloads = {model: load(args.scores / f"{model}.pt") for model in MODELS}
    trajectory_names = tuple(payloads["base"]["records"])
    if any(tuple(payloads[model]["records"]) != trajectory_names for model in MODELS):
        raise ValueError("Score files have different trajectory order")

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for trajectory in trajectory_names:
        records = {model: payloads[model]["records"][trajectory] for model in MODELS}
        tokens = [int(value) for value in records["base"]["response_tokens"]]
        if any([int(value) for value in records[model]["response_tokens"]] != tokens for model in MODELS):
            raise ValueError(f"Token mismatch: {trajectory}")
        rows: list[dict[str, Any]] = []
        for position, token_id in enumerate(tokens):
            left, right = max(0, position - 10), min(len(tokens), position + 11)
            row: dict[str, Any] = {
                "trajectory": trajectory,
                "position": position,
                "relative_position": (position + 0.5) / max(1, len(tokens)),
                "token_id": token_id,
                "token": tokenizer.decode([token_id], skip_special_tokens=False).replace("\n", "\\n"),
                "context": tokenizer.decode(tokens[left:right], skip_special_tokens=False).replace("\n", "\\n"),
                "is_special": int(token_id in special_ids),
            }
            for model in MODELS:
                row[f"p_{model}"] = probability(float(records[model]["chosen_log_probs"][position]))
                row[f"eos_{model}"] = probability(float(records[model]["eos_log_probs"][position]))
            rows.append(row)
        all_rows.extend(rows)
        summaries[trajectory] = {
            "sample_index": records["base"]["sample_index"],
            "reward": records["base"]["reward"],
            "status": records["base"]["status"],
            "label": records["base"]["label"],
            **summarize(rows),
        }

    top_rows: list[dict[str, Any]] = []
    for trajectory in trajectory_names:
        rows = [row for row in all_rows if row["trajectory"] == trajectory and not row["is_special"]]
        top_rows += ranked(
            rows,
            "base_high_conf_teacher_suppression_bernoulli_exceeds_vanilla",
            lambda row: row["p_base"] >= 0.9 and row["p_teacher"] < row["p_base"] and row["p_bernoulli"] < row["p_vanilla"],
            lambda row: row["p_vanilla"] - row["p_bernoulli"],
        )
        top_rows += ranked(
            rows,
            "correct_trajectory_token_favored_by_bernoulli",
            lambda row: "bernoulli_correct" in trajectory and row["p_bernoulli"] > row["p_vanilla"],
            lambda row: row["p_bernoulli"] - row["p_vanilla"],
        )
        top_rows += ranked(
            rows,
            "eos_probability_reduced_by_bernoulli",
            lambda row: row["relative_position"] < 0.95 and row["eos_bernoulli"] < row["eos_vanilla"],
            lambda row: row["eos_vanilla"] - row["eos_bernoulli"],
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "selected_token_metrics.csv", all_rows)
    write_csv(args.output_dir / "ranked_token_events.csv", top_rows)
    metadata = {
        "definition": {
            "same_prefix": "All four models score the exact same saved token sequence and prefixes.",
            "high_confidence": "p_base(chosen token | prefix) >= 0.9",
            "teacher_suppression": "p_teacher(chosen token | prefix) < p_base(chosen token | prefix)",
            "eos_probability": "sum of configured Qwen EOS/end-of-message token probabilities at each saved prefix",
        },
        "summaries": summaries,
    }
    (args.output_dir / "selected_case_metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
