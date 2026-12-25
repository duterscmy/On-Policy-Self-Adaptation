#!/usr/bin/env python3
"""Aggregate same-prefix probabilities over all Bernoulli-correct paired cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


MODELS = ("base", "teacher", "vanilla", "bernoulli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--score", action="append", required=True, metavar="MODEL:PATH")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sample_key(sample: Sample) -> str:
    values = array("I", (int(token) for token in sample.tokens))
    digest = hashlib.sha256(values.tobytes()).hexdigest()[:24]
    return f"{sample.index}:{len(sample.tokens)}:{digest}"


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def load_scores(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(path)
    return payload["records"]


def probability(value: float) -> float:
    return min(1.0, max(0.0, math.exp(float(value))))


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    samples = {int(sample.index): sample for sample in load_samples(args.source)}
    score_paths = dict(value.split(":", 1) for value in args.score)
    if set(score_paths) != set(MODELS):
        raise ValueError(f"Need scores for {MODELS}; got {sorted(score_paths)}")
    scores = {model: load_scores(Path(path)) for model, path in score_paths.items()}
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))

    token_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for case in candidates:
        sample_index = int(case["bernoulli"]["sample_index"])
        sample = samples[sample_index]
        key = sample_key(sample)
        records = {model: scores[model].get(key) for model in MODELS}
        if any(record is None for record in records.values()):
            missing = [model for model, record in records.items() if record is None]
            raise ValueError(f"case {case['case_id']} missing scores: {missing}")
        length = int(sample.response_length)
        tokens = [int(value) for value in sample.tokens[-length:]]
        columns = {model: records[model]["chosen_log_probs"] for model in MODELS}
        if any(len(values) != length for values in columns.values()):
            raise ValueError(f"case {case['case_id']}: score length mismatch")
        current: list[dict[str, Any]] = []
        for position, token_id in enumerate(tokens):
            if token_id in special_ids:
                continue
            left, right = max(0, position - 8), min(length, position + 9)
            row: dict[str, Any] = {
                "case_id": case["case_id"],
                "case_type": case["case_type"],
                "sample_index": sample_index,
                "position": position,
                "relative_position": (position + 0.5) / length,
                "token_id": token_id,
                "token": tokenizer.decode([token_id], skip_special_tokens=False).replace("\n", "\\n"),
                "context": tokenizer.decode(tokens[left:right], skip_special_tokens=False).replace("\n", "\\n"),
            }
            for model in MODELS:
                row[f"p_{model}"] = probability(columns[model][position])
            current.append(row)
        token_rows.extend(current)
        high = [row for row in current if row["p_base"] >= 0.9]
        high_suppress = [row for row in high if row["p_teacher"] < row["p_base"]]
        case_rows.append({
            "case_id": case["case_id"],
            "case_type": case["case_type"],
            "problem_ordinal": case["problem_ordinal"],
            "sample_slot": case["sample_slot"],
            "sample_index": sample_index,
            "reference_all_four_wrong": int(all(not item["correct"] for item in case["all_samples"][case["case_type"].split("_wrong_", 1)[0]])),
            "reference_length": case["reference"]["response_length"],
            "bernoulli_length": case["bernoulli"]["response_length"],
            "length_delta": case["bernoulli"]["response_length"] - case["reference"]["response_length"],
            "token_count": len(current),
            "base_high_conf_token_count": len(high),
            "base_high_conf_share": len(high) / len(current) if current else None,
            "base_high_conf_teacher_suppression_count": len(high_suppress),
            "vanilla_direction_agreement_on_high_conf_suppression": mean([float(row["p_vanilla"] < row["p_base"]) for row in high_suppress]),
            "bernoulli_direction_agreement_on_high_conf_suppression": mean([float(row["p_bernoulli"] < row["p_base"]) for row in high_suppress]),
            "vanilla_mean_high_conf_suppression": mean([row["p_base"] - row["p_vanilla"] for row in high_suppress]),
            "bernoulli_mean_high_conf_suppression": mean([row["p_base"] - row["p_bernoulli"] for row in high_suppress]),
            "vanilla_mean_teacher_gap_reduction": mean([abs(row["p_teacher"] - row["p_base"]) - abs(row["p_teacher"] - row["p_vanilla"]) for row in high_suppress]),
            "bernoulli_mean_teacher_gap_reduction": mean([abs(row["p_teacher"] - row["p_base"]) - abs(row["p_teacher"] - row["p_bernoulli"]) for row in high_suppress]),
            "bernoulli_minus_vanilla_mean_chosen_probability": mean([row["p_bernoulli"] - row["p_vanilla"] for row in current]),
            "bernoulli_closer_to_teacher_than_vanilla_fraction": mean([float(abs(row["p_teacher"] - row["p_bernoulli"]) < abs(row["p_teacher"] - row["p_vanilla"])) for row in current]),
        })

    aggregate: dict[str, Any] = {}
    for case_type in sorted({row["case_type"] for row in case_rows}):
        current_cases = [row for row in case_rows if row["case_type"] == case_type]
        current_tokens = [row for row in token_rows if row["case_type"] == case_type]
        high_suppress = [row for row in current_tokens if row["p_base"] >= 0.9 and row["p_teacher"] < row["p_base"]]
        aggregate[case_type] = {
            "num_pairs": len(current_cases),
            "num_unique_bernoulli_trajectories": len({row["sample_index"] for row in current_cases}),
            "num_strong_reference_all_four_wrong_pairs": sum(row["reference_all_four_wrong"] for row in current_cases),
            "mean_length_delta_tokens": mean([float(row["length_delta"]) for row in current_cases]),
            "median_length_delta_tokens": sorted(row["length_delta"] for row in current_cases)[len(current_cases) // 2],
            "base_high_conf_teacher_suppression_tokens": len(high_suppress),
            "vanilla_direction_agreement": mean([float(row["p_vanilla"] < row["p_base"]) for row in high_suppress]),
            "bernoulli_direction_agreement": mean([float(row["p_bernoulli"] < row["p_base"]) for row in high_suppress]),
            "vanilla_mean_suppression": mean([row["p_base"] - row["p_vanilla"] for row in high_suppress]),
            "bernoulli_mean_suppression": mean([row["p_base"] - row["p_bernoulli"] for row in high_suppress]),
            "vanilla_mean_teacher_gap_reduction": mean([abs(row["p_teacher"] - row["p_base"]) - abs(row["p_teacher"] - row["p_vanilla"]) for row in high_suppress]),
            "bernoulli_mean_teacher_gap_reduction": mean([abs(row["p_teacher"] - row["p_base"]) - abs(row["p_teacher"] - row["p_bernoulli"]) for row in high_suppress]),
        }

    ranked_rows: list[dict[str, Any]] = []
    for category, predicate, score in (
        (
            "high_conf_teacher_suppression_bernoulli_exceeds_vanilla",
            lambda row: row["p_base"] >= 0.9 and row["p_teacher"] < row["p_base"] and row["p_bernoulli"] < row["p_vanilla"],
            lambda row: row["p_vanilla"] - row["p_bernoulli"],
        ),
        (
            "correct_token_favored_by_bernoulli",
            lambda row: row["p_bernoulli"] > row["p_vanilla"],
            lambda row: row["p_bernoulli"] - row["p_vanilla"],
        ),
    ):
        selected = sorted((row for row in token_rows if predicate(row)), key=score, reverse=True)[:200]
        for row in selected:
            ranked_rows.append({"category": category, "rank_score": score(row), **row})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "population_case_metrics.csv", case_rows)
    write_csv(args.output_dir / "population_ranked_token_events.csv", ranked_rows)
    (args.output_dir / "population_summary.json").write_text(
        json.dumps({"definitions": {
            "case_pair": "same AIME24 problem and sample slot; reference reward=0 and Bernoulli reward=1",
            "high_confidence": "p_base(chosen token | exact Bernoulli prefix) >= 0.9",
            "same_prefix": True,
        }, "aggregate": aggregate, "score_files": score_paths}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
