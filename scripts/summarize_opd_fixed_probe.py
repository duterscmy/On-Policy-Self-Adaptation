#!/usr/bin/env python3
"""Summarize generated and fixed-trajectory OPD probe dumps."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import torch

from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample


MARKERS = {
    "planning": ("we need", "let's", "let us", "first", "second"),
    "transition": ("therefore", "thus", "hence", "so", "finally"),
    "verification": ("check", "verify"),
    "alternative": ("however", "alternatively", "another way", "suppose", "consider"),
    "answer": ("answer", "boxed"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--hf-checkpoint", required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    return [Sample.from_dict(sample) if isinstance(sample, dict) else sample for sample in samples]


def finite_mean(values: list[float]) -> float | None:
    values = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.fmean(values) if values else None


def probability_mean(log_probs: list[float]) -> float | None:
    return finite_mean([math.exp(value) for value in log_probs if math.isfinite(value)])


def reward_value(sample: Sample) -> float | None:
    reward = sample.reward
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "math", "accuracy"):
            if isinstance(reward.get(key), (int, float)):
                return float(reward[key])
    return None


def quartile_values(values: list[float]) -> dict[str, float | None]:
    labels = ("q1", "q2", "q3", "q4")
    output: dict[str, float | None] = {}
    size = len(values)
    for index, label in enumerate(labels):
        start = size * index // 4
        end = size * (index + 1) // 4
        output[label] = probability_mean(values[start:end])
    output["last_128"] = probability_mean(values[-128:])
    output["last_token"] = probability_mean(values[-1:])
    return output


def aggregate_score(samples: list[Sample], label: str) -> dict[str, Any]:
    chosen: list[float] = []
    eos_by_sample: list[list[float]] = []
    teacher: list[float] = []
    by_outcome: dict[str, list[float]] = {"correct": [], "incorrect": []}
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        if label not in scores:
            continue
        current = scores[label]["chosen_log_probs"]
        chosen.extend(current)
        eos_by_sample.append(scores[label]["eos_log_probs"])
        outcome = "correct" if (reward_value(sample) or 0) > 0 else "incorrect"
        by_outcome[outcome].extend(current)
        if "teacher" in scores:
            teacher.extend(scores["teacher"]["chosen_log_probs"])

    eos_quartiles: dict[str, float | None] = {}
    for key in ("q1", "q2", "q3", "q4", "last_128", "last_token"):
        values = [quartile_values(item)[key] for item in eos_by_sample]
        eos_quartiles[key] = finite_mean([value for value in values if value is not None])

    result: dict[str, Any] = {
        "num_scored_samples": len(eos_by_sample),
        "chosen_logprob_mean": finite_mean(chosen),
        "chosen_probability_mean": probability_mean(chosen),
        "eos_probability": eos_quartiles,
        "correct_chosen_probability_mean": probability_mean(by_outcome["correct"]),
        "incorrect_chosen_probability_mean": probability_mean(by_outcome["incorrect"]),
    }
    if teacher and len(teacher) == len(chosen):
        result["teacher_chosen_probability_mean"] = probability_mean(teacher)
        result["teacher_minus_student_logprob_mean"] = finite_mean(
            [teacher_value - student_value for teacher_value, student_value in zip(teacher, chosen)]
        )
    return result


def generation_summary(samples: list[Sample], label: str) -> dict[str, Any]:
    lengths = [int(sample.response_length) for sample in samples]
    rewards = [value for sample in samples if (value := reward_value(sample)) is not None]
    total_tokens = sum(lengths)
    marker_counts: dict[str, int] = {}
    for category, terms in MARKERS.items():
        expression = re.compile("|".join(re.escape(term) for term in terms), flags=re.IGNORECASE)
        marker_counts[category] = sum(len(expression.findall(sample.response or "")) for sample in samples)

    status_counts: dict[str, int] = {}
    for sample in samples:
        status = sample.status.value if hasattr(sample.status, "value") else str(sample.status)
        status_counts[status] = status_counts.get(status, 0) + 1

    return {
        "num_samples": len(samples),
        "accuracy": finite_mean(rewards),
        "response_tokens_mean": finite_mean(lengths),
        "response_tokens_median": statistics.median(lengths) if lengths else None,
        "response_tokens_max": max(lengths) if lengths else None,
        "status_counts": status_counts,
        "markers_per_1000_tokens": {
            category: 1000 * count / total_tokens if total_tokens else None
            for category, count in marker_counts.items()
        },
        "scores": aggregate_score(samples, label),
    }


def tokenized_marker_patterns(tokenizer: Any) -> dict[str, list[list[int]]]:
    patterns: dict[str, list[list[int]]] = {}
    for category, terms in MARKERS.items():
        patterns[category] = []
        for term in terms:
            for variant in (term, " " + term, "\n" + term, term.capitalize(), " " + term.capitalize()):
                token_ids = tokenizer.encode(variant, add_special_tokens=False)
                if token_ids and token_ids not in patterns[category]:
                    patterns[category].append(token_ids)
    return patterns


def marker_positions(tokens: list[int], patterns: list[list[int]]) -> set[int]:
    positions: set[int] = set()
    for pattern in patterns:
        width = len(pattern)
        for start in range(max(0, len(tokens) - width + 1)):
            if tokens[start : start + width] == pattern:
                positions.update(range(start, start + width))
    return positions


def fixed_marker_summary(samples: list[Sample], tokenizer: Any, labels: list[str]) -> dict[str, Any]:
    patterns = tokenized_marker_patterns(tokenizer)
    output: dict[str, Any] = {}
    for category, category_patterns in patterns.items():
        output[category] = {}
        for label in labels:
            values: list[float] = []
            for sample in samples:
                scores = getattr(sample, "probe_scores", {}) or {}
                if label not in scores:
                    continue
                response_tokens = [int(value) for value in sample.tokens[-int(sample.response_length) :]]
                positions = marker_positions(response_tokens, category_patterns)
                chosen = scores[label]["chosen_log_probs"]
                values.extend(chosen[index] for index in positions if index < len(chosen))
            output[category][label] = {
                "num_marker_tokens": len(values),
                "chosen_logprob_mean": finite_mean(values),
                "chosen_probability_mean": probability_mean(values),
            }
    return output


def merge_fixed(base_samples: list[Sample], final_samples: list[Sample]) -> list[Sample]:
    final_by_key = {
        (sample.index, tuple(int(value) for value in sample.tokens)): sample for sample in final_samples
    }
    for sample in base_samples:
        key = (sample.index, tuple(int(value) for value in sample.tokens))
        peer = final_by_key.get(key)
        if peer is None:
            raise ValueError(f"Fixed sample missing from final cross-score: index={sample.index}")
        scores = dict(getattr(sample, "probe_scores", {}) or {})
        scores.update(getattr(peer, "probe_scores", {}) or {})
        sample.probe_scores = scores
    return base_samples


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_report(summary: dict[str, Any]) -> str:
    lines = ["# Bernoulli OPD fixed probe — seed 5678", "", "## Independently generated behavior", ""]
    lines += [
        "| checkpoint | accuracy | mean tokens | truncated | chosen p | EOS p (last 128) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, item in summary["generation"].items():
        lines.append(
            "| " + " | ".join(
                [
                    label,
                    fmt(item["accuracy"]),
                    fmt(item["response_tokens_mean"]),
                    str(item["status_counts"].get("truncated", 0)),
                    fmt(item["scores"]["chosen_probability_mean"]),
                    fmt(item["scores"]["eos_probability"]["last_128"]),
                ]
            ) + " |"
        )

    lines += ["", "## Step-39 fixed trajectories rescored by every checkpoint", ""]
    lines += [
        "| scorer | chosen log p | chosen p | teacher − student log p | EOS q1 | EOS q4 | EOS last 128 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in summary["fixed_step39"].items():
        eos = item["eos_probability"]
        lines.append(
            "| " + " | ".join(
                [
                    label,
                    fmt(item["chosen_logprob_mean"]),
                    fmt(item["chosen_probability_mean"]),
                    fmt(item.get("teacher_minus_student_logprob_mean")),
                    fmt(eos["q1"]),
                    fmt(eos["q4"]),
                    fmt(eos["last_128"]),
                ]
            ) + " |"
        )
    lines += ["", "Full marker-frequency and marker-token statistics are in `summary.json`.", ""]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    generated_paths = {
        label: args.probe_dir / f"generated_{label}" / "rollout_data" / "eval_0.pt"
        for label in ("base", "step39", "step199")
    }
    cross_base = args.probe_dir / "cross_step39_scored_by_base.pt"
    cross_final = args.probe_dir / "cross_step39_scored_by_step199.pt"
    required = [*generated_paths.values(), cross_base, cross_final]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing fixed-probe inputs:\n" + "\n".join(missing))

    generated = {label: load_samples(path) for label, path in generated_paths.items()}
    fixed_samples = merge_fixed(load_samples(cross_base), load_samples(cross_final))
    labels = ["base", "step39", "step199"]
    tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    summary = {
        "seed": 5678,
        "rollout_seed": 43,
        "generation": {label: generation_summary(generated[label], label) for label in labels},
        "fixed_step39": {label: aggregate_score(fixed_samples, label) for label in labels},
        "fixed_step39_marker_tokens": fixed_marker_summary(fixed_samples, tokenizer, labels),
    }

    output_json = args.output_json or args.probe_dir / "summary.json"
    output_md = args.output_md or args.probe_dir / "summary.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    output_md.write_text(markdown_report(summary))
    print(output_md.read_text())


if __name__ == "__main__":
    main()
