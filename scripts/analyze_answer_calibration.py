#!/usr/bin/env python3
"""Measure answer-level consistency calibration from repeated math rollouts.

The confidence for a problem is the empirical frequency of the modal extracted
answer among K samples.  The prediction is that modal answer (ties are broken
by the earliest generated sample), and correctness comes from Slime's saved
math reward.  This is intentionally called *consistency ECE*: sampled-token
probabilities are not probabilities that a complete mathematical answer is
correct.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from slime.rollout.rm_hub.math_utils import (
    extract_answer,
    grade_answer_mathd,
    grade_answer_sympy,
    mathd_normalize_answer,
)
from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="KEY:LABEL:DUMP",
        help="model key, display label, and saved eval dump; repeat in table order",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--dataset", default="AIME24")
    return parser.parse_args()


def parse_model(value: str) -> tuple[str, str, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --model value {value!r}; expected KEY:LABEL:DUMP")
    return parts[0], parts[1], Path(parts[2])


def load_samples(path: Path) -> list[Sample]:
    if path.suffix == ".jsonl":
        samples: list[Sample] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                samples.append(
                    Sample(
                        index=int(row["index"]),
                        prompt=row["prompt"],
                        response=str(row["response"]),
                        label=row.get("label"),
                        reward=row.get("reward"),
                        status=Sample.Status(row.get("status", "completed")),
                    )
                )
        return samples
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def reward_value(sample: Sample) -> float:
    reward = sample.reward
    if isinstance(reward, (float, int)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            value = reward.get(key)
            if isinstance(value, (float, int)):
                return float(value)
    raise ValueError(f"sample {sample.index} has no scalar correctness reward: {reward!r}")


def prompt_key(sample: Sample) -> str:
    return json.dumps(
        {"prompt": sample.prompt, "label": sample.label},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def normalized_answer(response: str) -> tuple[str, str | None]:
    answer = extract_answer(response)
    if answer is None:
        return "<INVALID>", None
    try:
        normalized = mathd_normalize_answer(answer)
    except Exception:
        normalized = None
    normalized = normalized or answer.strip()
    return normalized, answer


def answers_equal(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if left.strip() == right.strip():
        return True
    try:
        return bool(
            grade_answer_mathd(left, right)
            or grade_answer_mathd(right, left)
            or grade_answer_sympy(left, right)
            or grade_answer_sympy(right, left)
        )
    except Exception:
        return False


def answer_clusters(answers: Sequence[str | None]) -> list[list[int]]:
    """Return deterministic semantic-equivalence clusters of answer indices."""
    parent = list(range(len(answers)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left in range(len(answers)):
        for right in range(left + 1, len(answers)):
            if answers_equal(answers[left], answers[right]):
                union(left, right)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(answers)):
        grouped[find(index)].append(index)
    return sorted(grouped.values(), key=lambda members: members[0])


def build_problem_rows(samples: Sequence[Sample]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[prompt_key(sample)].append(sample)

    rows: list[dict[str, Any]] = []
    for key, group in grouped.items():
        group.sort(key=lambda sample: sample.index if sample.index is not None else -1)
        normalized_and_raw = [normalized_answer(sample.response) for sample in group]
        normalized = [value[0] for value in normalized_and_raw]
        raw_answers = [value[1] for value in normalized_and_raw]
        clusters = answer_clusters(raw_answers)
        max_count = max(len(cluster) for cluster in clusters)
        modal_clusters = [cluster for cluster in clusters if len(cluster) == max_count]
        selected = modal_clusters[0]
        selected_rewards = [reward_value(group[index]) for index in selected]
        if max(selected_rewards) - min(selected_rewards) > 1e-9:
            raise ValueError(
                "Equivalent answers received inconsistent rewards for prompt "
                f"{key[:160]}: {selected_rewards}"
            )
        correct = selected_rewards[0]
        if not (0.0 <= correct <= 1.0):
            raise ValueError(f"Expected binary/soft correctness in [0,1], got {correct}")
        rows.append(
            {
                "problem_key": key,
                "prompt_index": min(
                    sample.index for sample in group if sample.index is not None
                ),
                "num_samples": len(group),
                "num_answer_clusters": len(clusters),
                "num_modal_clusters": len(modal_clusters),
                "tie": len(modal_clusters) > 1,
                "modal_count": max_count,
                "confidence": max_count / len(group),
                "correct": correct,
                "modal_answer": normalized[selected[0]],
                "invalid_fraction": sum(answer is None for answer in raw_answers) / len(group),
            }
        )
    rows.sort(key=lambda row: (row["prompt_index"], row["problem_key"]))
    return rows


def reliability_rows(rows: Sequence[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    if bins <= 0:
        raise ValueError("--bins must be positive")
    bucketed: list[list[dict[str, Any]]] = [[] for _ in range(bins)]
    for row in rows:
        confidence = float(row["confidence"])
        index = min(bins - 1, max(0, int(confidence * bins)))
        bucketed[index].append(row)

    output: list[dict[str, Any]] = []
    for index, bucket in enumerate(bucketed):
        count = len(bucket)
        mean_confidence = sum(float(row["confidence"]) for row in bucket) / count if count else None
        accuracy = sum(float(row["correct"]) for row in bucket) / count if count else None
        output.append(
            {
                "bin_index": index,
                "bin_lower": index / bins,
                "bin_upper": (index + 1) / bins,
                "count": count,
                "fraction": count / len(rows) if rows else 0.0,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "absolute_gap": abs(mean_confidence - accuracy) if count else None,
                "signed_gap_confidence_minus_accuracy": mean_confidence - accuracy if count else None,
            }
        )
    return output


def metrics(rows: Sequence[dict[str, Any]], bins: int) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot compute calibration metrics from zero problems")
    reliability = reliability_rows(rows, bins)
    ece = sum(row["fraction"] * row["absolute_gap"] for row in reliability if row["count"])
    rmsce = math.sqrt(
        sum(row["fraction"] * row["absolute_gap"] ** 2 for row in reliability if row["count"])
    )
    mce = max(row["absolute_gap"] for row in reliability if row["count"])
    accuracy = sum(float(row["correct"]) for row in rows) / len(rows)
    mean_confidence = sum(float(row["confidence"]) for row in rows) / len(rows)
    brier = sum(
        (float(row["confidence"]) - float(row["correct"])) ** 2 for row in rows
    ) / len(rows)
    epsilon = 1e-12
    nll = -sum(
        float(row["correct"]) * math.log(max(epsilon, float(row["confidence"])))
        + (1.0 - float(row["correct"]))
        * math.log(max(epsilon, 1.0 - float(row["confidence"])))
        for row in rows
    ) / len(rows)
    return {
        "ece": ece,
        "rmsce": rmsce,
        "mce": mce,
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "signed_calibration_gap": mean_confidence - accuracy,
        "brier": brier,
        "nll": nll,
        "tie_fraction": sum(bool(row["tie"]) for row in rows) / len(rows),
        "invalid_fraction": sum(float(row["invalid_fraction"]) for row in rows) / len(rows),
    }


def percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_intervals(
    rows: Sequence[dict[str, Any]], bins: int, repeats: int, rng: random.Random
) -> dict[str, tuple[float, float]]:
    if repeats <= 0:
        return {}
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(repeats):
        sampled = [rows[rng.randrange(len(rows))] for _ in rows]
        for key, value in metrics(sampled, bins).items():
            distributions[key].append(value)
    return {
        key: (percentile(values, 0.025), percentile(values, 0.975))
        for key, values in distributions.items()
    }


def paired_delta_intervals(
    model_rows: Sequence[dict[str, Any]],
    base_rows: Sequence[dict[str, Any]],
    bins: int,
    repeats: int,
    rng: random.Random,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    model_by_key = {row["problem_key"]: row for row in model_rows}
    base_by_key = {row["problem_key"]: row for row in base_rows}
    keys = sorted(model_by_key.keys() & base_by_key.keys())
    if len(keys) != len(model_by_key) or len(keys) != len(base_by_key):
        raise ValueError("Base and comparison model do not contain the same prompt/label set")
    point_model = metrics([model_by_key[key] for key in keys], bins)
    point_base = metrics([base_by_key[key] for key in keys], bins)
    point = {key: point_model[key] - point_base[key] for key in point_model}
    if repeats <= 0:
        return point, {}

    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(repeats):
        sampled_keys = [keys[rng.randrange(len(keys))] for _ in keys]
        model_values = metrics([model_by_key[key] for key in sampled_keys], bins)
        base_values = metrics([base_by_key[key] for key in sampled_keys], bins)
        for key in point:
            distributions[key].append(model_values[key] - base_values[key])
    intervals = {
        key: (percentile(values, 0.025), percentile(values, 0.975))
        for key, values in distributions.items()
    }
    return point, intervals


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(value: float | None) -> str:
    return "" if value is None else f"{100.0 * value:.2f}"


def write_markdown(path: Path, summaries: Sequence[dict[str, Any]], dataset: str, bins: int) -> None:
    lines = [
        f"# {dataset} answer-level consistency calibration",
        "",
        (
            "Confidence is the modal extracted-answer frequency among repeated samples. "
            "ECE uses equal-width bins; intervals are problem-level bootstrap 95% CIs."
        ),
        "",
        "| Model | Problems | K | Majority acc. | Mean conf. | ECE | Delta ECE vs Base | Brier | Tie rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        ece_ci = f"{percent(row['ece_ci_low'])}–{percent(row['ece_ci_high'])}"
        delta = "—"
        if row.get("delta_ece_vs_base") is not None:
            delta = (
                f"{percent(row['delta_ece_vs_base'])} "
                f"[{percent(row['delta_ece_vs_base_ci_low'])}, {percent(row['delta_ece_vs_base_ci_high'])}]"
            )
        lines.append(
            f"| {row['model']} | {row['num_problems']} | {row['samples_per_problem']} | "
            f"{percent(row['accuracy'])}% | {percent(row['mean_confidence'])}% | "
            f"{percent(row['ece'])}% ({ece_ci}) | {delta} | {row['brier']:.4f} | "
            f"{percent(row['tie_fraction'])}% |"
        )
    lines.extend(
        [
            "",
            f"ECE bins: {bins}. Lower ECE/Brier is better. Delta intervals are paired by problem.",
            "",
            (
                "Caveat: consistency confidence is a sampling-based answer-level proxy, not a direct "
                "model probability of correctness. Small K makes confidence discrete and increases tie bias."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parsed_models = [parse_model(value) for value in args.model]
    if sum(key == "base" for key, _, _ in parsed_models) != 1:
        raise ValueError("Exactly one --model entry must use key 'base'")

    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, str] = {}
    dumps: dict[str, str] = {}
    for key, label, dump in parsed_models:
        if key in rows_by_model:
            raise ValueError(f"Duplicate model key: {key}")
        if not dump.is_file():
            raise FileNotFoundError(dump)
        rows_by_model[key] = build_problem_rows(load_samples(dump))
        labels[key] = label
        dumps[key] = str(dump)

    base_rows = rows_by_model["base"]
    summaries: list[dict[str, Any]] = []
    all_problem_rows: list[dict[str, Any]] = []
    all_reliability_rows: list[dict[str, Any]] = []
    for model_index, (key, _, _) in enumerate(parsed_models):
        rows = rows_by_model[key]
        point = metrics(rows, args.bins)
        intervals = bootstrap_intervals(
            rows, args.bins, args.bootstrap, random.Random(args.seed + model_index)
        )
        sample_counts = sorted({int(row["num_samples"]) for row in rows})
        if len(sample_counts) != 1:
            raise ValueError(f"{key} has unequal samples per problem: {sample_counts}")
        summary: dict[str, Any] = {
            "model_key": key,
            "model": labels[key],
            "dump": dumps[key],
            "num_problems": len(rows),
            "samples_per_problem": sample_counts[0],
            **point,
        }
        for metric_name, (low, high) in intervals.items():
            summary[f"{metric_name}_ci_low"] = low
            summary[f"{metric_name}_ci_high"] = high
        for metric_name, value in point.items():
            summary.setdefault(f"{metric_name}_ci_low", value)
            summary.setdefault(f"{metric_name}_ci_high", value)

        if key == "base":
            for metric_name in point:
                summary[f"delta_{metric_name}_vs_base"] = 0.0
                summary[f"delta_{metric_name}_vs_base_ci_low"] = 0.0
                summary[f"delta_{metric_name}_vs_base_ci_high"] = 0.0
        else:
            deltas, delta_intervals = paired_delta_intervals(
                rows,
                base_rows,
                args.bins,
                args.bootstrap,
                random.Random(args.seed + 10_000 + model_index),
            )
            for metric_name, value in deltas.items():
                summary[f"delta_{metric_name}_vs_base"] = value
                low, high = delta_intervals.get(metric_name, (None, None))
                summary[f"delta_{metric_name}_vs_base_ci_low"] = low
                summary[f"delta_{metric_name}_vs_base_ci_high"] = high
        summaries.append(summary)

        for row in rows:
            all_problem_rows.append({"model_key": key, "model": labels[key], **row})
        for row in reliability_rows(rows, args.bins):
            all_reliability_rows.append({"model_key": key, "model": labels[key], **row})

    write_csv(args.output_dir / "model_summary.csv", summaries)
    write_csv(args.output_dir / "problem_predictions.csv", all_problem_rows)
    write_csv(args.output_dir / "reliability_bins.csv", all_reliability_rows)
    write_markdown(args.output_dir / "README.md", summaries, args.dataset, args.bins)
    metadata = {
        "dataset": args.dataset,
        "confidence_definition": "modal extracted-answer frequency among K sampled responses",
        "prediction_definition": "modal answer; generation-order tie break",
        "correctness_definition": "saved Slime math reward for the selected answer cluster",
        "ece_bins": args.bins,
        "bootstrap_repeats": args.bootstrap,
        "bootstrap_seed": args.seed,
        "models": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
