#!/usr/bin/env python3
"""Compare Vanilla and Bernoulli token-gradient mass in fixed pS bins.

This consumes already-scored student rollouts.  It does not run either model.
The two supported input formats correspond to the original Qwen parquet probe
and the later Slime/DeepSeek ``eval_0.pt`` probe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import pandas as pd
import torch

from slime.utils.types import Sample


BIN_LABELS = [f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-parquet", type=Path, required=True)
    parser.add_argument("--deepseek-probe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def bin_index(probability: float) -> int:
    return min(9, max(0, int(probability * 10)))


def aggregate(pairs: list[tuple[float, float]], label: str) -> dict[str, object]:
    counts = [0] * 10
    signed_gap_sums = [0.0] * 10
    absolute_gap_sums = [0.0] * 10
    vanilla_sums = [0.0] * 10
    bernoulli_sums = [0.0] * 10

    for student_logprob, teacher_logprob in pairs:
        if not math.isfinite(student_logprob) or not math.isfinite(teacher_logprob):
            continue
        student_probability = min(1.0, max(0.0, math.exp(student_logprob)))
        teacher_probability = min(1.0, max(0.0, math.exp(teacher_logprob)))
        signed_gap = teacher_probability - student_probability
        index = bin_index(student_probability)
        counts[index] += 1
        signed_gap_sums[index] += signed_gap
        absolute_gap_sums[index] += abs(signed_gap)
        vanilla_sums[index] += abs(teacher_logprob - student_logprob) * (1.0 - student_probability)
        bernoulli_sums[index] += abs(signed_gap)

    token_count = sum(counts)
    if not token_count:
        raise ValueError(f"no finite paired token scores for {label}")
    total_vanilla = sum(vanilla_sums)
    total_bernoulli = sum(bernoulli_sums)
    bins = []
    for index, probability_bin in enumerate(BIN_LABELS):
        count = counts[index]
        bins.append(
            {
                "probability_bin": probability_bin,
                "count": count,
                "token_share_percent": 100.0 * count / token_count,
                "signed_probability_gap_mean": signed_gap_sums[index] / count if count else 0.0,
                "absolute_probability_gap_mean": absolute_gap_sums[index] / count if count else 0.0,
                "vanilla_gradient_proxy_sum": vanilla_sums[index],
                "vanilla_gradient_proxy_mass_percent": (
                    100.0 * vanilla_sums[index] / total_vanilla if total_vanilla else 0.0
                ),
                "bernoulli_gradient_proxy_sum": bernoulli_sums[index],
                "bernoulli_gradient_proxy_mass_percent": (
                    100.0 * bernoulli_sums[index] / total_bernoulli if total_bernoulli else 0.0
                ),
            }
        )
    return {
        "label": label,
        "token_count": token_count,
        "vanilla_gradient_proxy_total": total_vanilla,
        "bernoulli_gradient_proxy_total": total_bernoulli,
        "bins": bins,
    }


def load_qwen(path: Path) -> list[tuple[float, float]]:
    frame = pd.read_parquet(path, columns=["student_logprob", "teacher_logprob"])
    return list(
        zip(
            frame["student_logprob"].astype(float),
            frame["teacher_logprob"].astype(float),
            strict=True,
        )
    )


def load_deepseek(path: Path) -> list[tuple[float, float]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = [Sample.from_dict(item) if isinstance(item, dict) else item for item in payload["samples"]]
    pairs: list[tuple[float, float]] = []
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        student_scores = scores["base"]["chosen_log_probs"]
        teacher_scores = scores["teacher"]["chosen_log_probs"]
        if len(student_scores) != len(teacher_scores):
            raise ValueError(f"score length mismatch for sample {sample.index}")
        pairs.extend(
            (float(student), float(teacher))
            for student, teacher in zip(student_scores, teacher_scores, strict=True)
        )
    return pairs


def main() -> None:
    args = parse_args()
    results = [
        aggregate(load_qwen(args.qwen_parquet), "Qwen3-1.7B student -> Qwen3-4B teacher"),
        aggregate(load_deepseek(args.deepseek_probe), "DeepSeek-R1-Distill-Qwen-1.5B student -> JustRL-1.5B teacher"),
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "definitions": {
            "signed_probability_gap_mean": "mean[pT(y_t) - pS(y_t)]",
            "absolute_probability_gap_mean": "mean[|pT(y_t) - pS(y_t)|]",
            "vanilla_gradient_proxy_sum": "sum[|log pT(y_t) - log pS(y_t)| * (1 - pS(y_t))]",
            "bernoulli_gradient_proxy_sum": "sum[|pT(y_t) - pS(y_t)|]",
        },
        "experiments": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    rows = []
    for result in results:
        for row in result["bins"]:
            rows.append({"experiment": result["label"], **row})
    with (args.output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
