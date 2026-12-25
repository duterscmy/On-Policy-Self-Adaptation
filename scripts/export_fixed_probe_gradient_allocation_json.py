#!/usr/bin/env python3
"""Export objective-gradient allocation on a fixed OPD probe rollout.

The probe dump must contain student-generated trajectories with chosen-token
log probabilities stored in ``sample.probe_scores`` for both the student and
teacher.  Every objective is evaluated on exactly the same tokens/prefixes, so
the resulting distributions isolate loss geometry from rollout behavior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from slime.utils.types import Sample


BIN_EDGES = np.linspace(0.0, 1.0, 11)
BIN_LABELS = [f"{left:.1f}-{right:.1f}" for left, right in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student-label", default="base")
    parser.add_argument("--teacher-label", default="teacher")
    parser.add_argument("--max-tokens-per-sample", type=int, default=0)
    parser.add_argument("--sure-alpha", type=float, default=1.0)
    parser.add_argument("--power-alpha", type=float, default=5.0)
    parser.add_argument("--balance-alpha", type=float, default=0.5)
    parser.add_argument("--balance-bins", type=int, default=10)
    parser.add_argument("--balance-max-weight", type=float, default=5.0)
    parser.add_argument("--student-model", default="")
    parser.add_argument("--teacher-model", default="")
    parser.add_argument("--dataset", default="")
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw_samples = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(item) if isinstance(item, dict) else item for item in raw_samples]


def collect_logprobs(
    samples: list[Sample], student_label: str, teacher_label: str, max_tokens: int
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    student_values: list[float] = []
    teacher_values: list[float] = []
    sequence_lengths: list[int] = []
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        if student_label not in scores or teacher_label not in scores:
            raise ValueError(
                f"Sample {sample.index} lacks scorer labels {student_label!r}/{teacher_label!r}; "
                f"available={sorted(scores)}"
            )
        student = scores[student_label]["chosen_log_probs"]
        teacher = scores[teacher_label]["chosen_log_probs"]
        if len(student) != len(teacher):
            raise ValueError(f"Score length mismatch for sample {sample.index}: {len(student)} vs {len(teacher)}")
        length = min(len(student), max_tokens) if max_tokens > 0 else len(student)
        sequence_lengths.append(length)
        student_values.extend(float(value) for value in student[:length])
        teacher_values.extend(float(value) for value in teacher[:length])
    student_array = np.asarray(student_values, dtype=np.float64)
    teacher_array = np.asarray(teacher_values, dtype=np.float64)
    finite = np.isfinite(student_array) & np.isfinite(teacher_array)
    return student_array[finite], teacher_array[finite], sequence_lengths


def method_statistics(values: np.ndarray, bin_index: np.ndarray, counts: np.ndarray) -> dict[str, object]:
    means = np.zeros(10, dtype=np.float64)
    sums = np.zeros(10, dtype=np.float64)
    for index in range(10):
        selected = values[bin_index == index]
        if selected.size:
            means[index] = selected.mean()
            sums[index] = selected.sum()
    total = float(sums.sum())
    mass_percent = 100.0 * sums / total if total else np.zeros_like(sums)
    return {
        "mean_gradient_proxy": means.tolist(),
        "total_gradient_proxy_mass_raw": sums.tolist(),
        "total_gradient_proxy_mass_percent": mass_percent.tolist(),
        "overall_mean_gradient_proxy": float(values.mean()) if values.size else 0.0,
        "total_gradient_proxy_mass_raw_sum": total,
        "nonzero_token_count": int(np.count_nonzero(values)),
        "nonzero_token_fraction": float(np.count_nonzero(values) / counts.sum()) if counts.sum() else 0.0,
    }


def binned_mean(values: np.ndarray, bin_index: np.ndarray) -> list[float]:
    output = np.zeros(10, dtype=np.float64)
    for index in range(10):
        selected = values[bin_index == index]
        if selected.size:
            output[index] = selected.mean()
    return output.tolist()


def main() -> None:
    args = parse_args()
    if args.max_tokens_per_sample < 0:
        raise ValueError("--max-tokens-per-sample must be non-negative")
    if args.sure_alpha < 0:
        raise ValueError("--sure-alpha must be non-negative")
    if args.power_alpha <= 0:
        raise ValueError("--power-alpha must be positive")
    if not 0 <= args.balance_alpha <= 1:
        raise ValueError("--balance-alpha must be in [0, 1]")
    if args.balance_bins < 2:
        raise ValueError("--balance-bins must be at least 2")
    if args.balance_max_weight < 1:
        raise ValueError("--balance-max-weight must be at least 1")

    samples = load_samples(args.input)
    student_logprob, teacher_logprob, sequence_lengths = collect_logprobs(
        samples,
        args.student_label,
        args.teacher_label,
        args.max_tokens_per_sample,
    )
    student_prob = np.exp(student_logprob).clip(0.0, 1.0)
    teacher_prob = np.exp(teacher_logprob).clip(0.0, 1.0)
    advantage = teacher_logprob - student_logprob
    one_minus_p = 1.0 - student_prob
    bin_index = np.minimum(9, np.maximum(0, (student_prob * 10).astype(np.int64)))
    counts = np.bincount(bin_index, minlength=10).astype(np.int64)

    vanilla = np.abs(advantage) * one_minus_p
    geometry = np.abs(advantage)
    bernoulli = np.abs(teacher_prob - student_prob)
    sure = vanilla * (1.0 + args.sure_alpha * one_minus_p)
    power_raw = np.abs(np.power(teacher_prob, args.power_alpha) - np.power(student_prob, args.power_alpha)) * one_minus_p
    power_scale = float(vanilla.mean() / power_raw.mean()) if power_raw.size and power_raw.mean() > 0 else 1.0
    power_proxy_mean_matched = power_raw * power_scale

    balance_bin = np.minimum(
        args.balance_bins - 1,
        np.maximum(0, (student_prob * args.balance_bins).astype(np.int64)),
    )
    balance_bin_mass = np.bincount(balance_bin, weights=bernoulli, minlength=args.balance_bins)
    active_balance_bins = balance_bin_mass > 1e-6
    balance_bin_weight = np.ones(args.balance_bins, dtype=np.float64)
    if args.balance_alpha > 0 and args.balance_max_weight > 1 and active_balance_bins.any():
        mean_active_mass = balance_bin_mass[active_balance_bins].mean()
        balance_bin_weight[active_balance_bins] = (
            mean_active_mass / balance_bin_mass[active_balance_bins]
        ) ** args.balance_alpha
        balance_weight = balance_bin_weight[balance_bin]
        balance_weight /= balance_weight.mean()
        lower = 1.0 / args.balance_max_weight
        upper = args.balance_max_weight
        upper_shrink = (
            (upper - 1.0) / (balance_weight.max() - 1.0)
            if balance_weight.max() > 1.0
            else 1.0
        )
        lower_shrink = (
            (1.0 - lower) / (1.0 - balance_weight.min())
            if balance_weight.min() < 1.0
            else 1.0
        )
        shrink = min(1.0, upper_shrink, lower_shrink)
        balance_weight = 1.0 + shrink * (balance_weight - 1.0)
    else:
        balance_weight = np.ones_like(bernoulli)
    balanced_bernoulli = bernoulli * balance_weight

    methods = {
        "vanilla": vanilla,
        "sure": sure,
        "power_opd": power_proxy_mean_matched,
        "geometry": geometry,
        "bernoulli": bernoulli,
        "balanced_bernoulli": balanced_bernoulli,
    }

    total_tokens = int(counts.sum())
    payload = {
        "title": "Fixed-rollout OPD gradient allocation by student-confidence bin",
        "description": (
            "All objectives are computed on the same base-student sampled tokens and prefixes. "
            "A common factor of two from the full-logit L1 norm is omitted for every objective."
        ),
        "source": {
            "input": str(args.input),
            "student_model": args.student_model,
            "teacher_model": args.teacher_model,
            "dataset": args.dataset,
            "trajectory_generator": args.student_label,
            "teacher_scorer": args.teacher_label,
            "num_sequences": len(samples),
            "num_tokens": total_tokens,
            "max_tokens_per_sequence_used": args.max_tokens_per_sample or None,
            "sequence_length_mean_after_cap": float(np.mean(sequence_lengths)),
            "sequence_length_median_after_cap": float(np.median(sequence_lengths)),
        },
        "probability_bins": BIN_LABELS,
        "bin_left_edges": BIN_EDGES[:-1].tolist(),
        "bin_right_edges": BIN_EDGES[1:].tolist(),
        "token_count": counts.tolist(),
        "token_share_percent": (100.0 * counts / total_tokens).tolist(),
        "bin_diagnostics": {
            "mean_student_probability": binned_mean(student_prob, bin_index),
            "mean_teacher_probability": binned_mean(teacher_prob, bin_index),
            "mean_absolute_probability_gap": binned_mean(np.abs(teacher_prob - student_prob), bin_index),
            "mean_absolute_log_probability_gap": binned_mean(np.abs(advantage), bin_index),
        },
        "definitions": {
            "vanilla": "abs(log(pT)-log(pS)) * (1-pS)",
            "sure": "abs(log(pT)-log(pS)) * (1-pS) * (1 + alpha*(1-pS)), alpha=1",
            "power_opd": (
                "abs(pT**alpha-pS**alpha) * (1-pS), alpha=5, multiplied by a global constant so its "
                "mean proxy on these fixed tokens equals Vanilla"
            ),
            "geometry": "abs(log(pT)-log(pS))",
            "bernoulli": "abs(pT-pS)",
            "balanced_bernoulli": (
                "abs(pT-pS) multiplied by a detached student-probability-bin balancing weight; "
                "alpha=0.5, 10 bins, valid-token mean initialized to 1, maximum weight ratio bounded by 5"
            ),
        },
        "scale_controls": {
            "power_opd_proxy_mean_match_factor": power_scale,
            "target": "vanilla overall_mean_gradient_proxy",
            "note": "This is a sampled-token proxy-scale control, not full-parameter update matching.",
            "balanced_bernoulli_weight_mean": float(balance_weight.mean()),
            "balanced_bernoulli_weight_min": float(balance_weight.min()),
            "balanced_bernoulli_weight_max": float(balance_weight.max()),
            "balanced_bernoulli_parameters": {
                "alpha": args.balance_alpha,
                "bins": args.balance_bins,
                "max_weight": args.balance_max_weight,
            },
        },
        "method_order": list(methods),
        "methods": {name: method_statistics(values, bin_index, counts) for name, values in methods.items()},
        "auxiliary_methods": {
            "power_opd_unscaled": method_statistics(power_raw, bin_index, counts),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "num_sequences": len(samples), "num_tokens": total_tokens}, indent=2))


if __name__ == "__main__":
    main()
