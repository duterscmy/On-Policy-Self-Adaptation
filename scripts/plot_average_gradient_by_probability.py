#!/usr/bin/env python3
"""Plot per-token OPD gradient proxies by student-probability bin.

The input is the fixed-rollout token table produced by
``score_fixed_qwen_rollouts_with_teachers.py``.  All objectives are evaluated
on exactly the same student-sampled tokens and teacher scores, so the plots
isolate the objective geometry rather than rollout differences.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


BIN_LABELS = [f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)]
METHODS = ("vanilla", "bernoulli", "balanced_bernoulli", "geometry", "sure")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-prefix", default="teacher4b")
    parser.add_argument("--sure-alpha", type=float, default=1.0)
    parser.add_argument("--balance-alpha", type=float, default=0.5)
    parser.add_argument("--balance-bins", type=int, default=10)
    parser.add_argument("--balance-max-weight", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sure_alpha < 0:
        raise ValueError("--sure-alpha must be non-negative")
    if not 0 <= args.balance_alpha <= 1:
        raise ValueError("--balance-alpha must be in [0, 1]")
    if args.balance_bins < 2:
        raise ValueError("--balance-bins must be at least 2")
    if args.balance_max_weight < 1:
        raise ValueError("--balance-max-weight must be at least 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(args.input)
    prefix = args.teacher_prefix
    required = {
        "student_prob",
        "student_logprob",
        f"{prefix}_prob",
        f"{prefix}_logprob",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")

    student_prob = frame["student_prob"].astype(float).clip(0.0, 1.0)
    teacher_prob = frame[f"{prefix}_prob"].astype(float).clip(0.0, 1.0)
    advantage = frame[f"{prefix}_logprob"].astype(float) - frame["student_logprob"].astype(float)
    one_minus_p = 1.0 - student_prob

    # These are the absolute sampled-token-logit gradient proxies used by the
    # training diagnostics.  A common factor of two (the full-logit L1 norm)
    # is intentionally omitted for every objective.
    frame["vanilla"] = advantage.abs() * one_minus_p
    frame["bernoulli"] = (teacher_prob - student_prob).abs()
    balance_bin = np.minimum(
        args.balance_bins - 1,
        np.maximum(0, (student_prob * args.balance_bins).astype(int)),
    )
    gap = frame["bernoulli"].to_numpy(dtype=float)
    bin_mass = np.bincount(balance_bin, weights=gap, minlength=args.balance_bins)
    active = bin_mass > 1e-6
    bin_weight = np.ones(args.balance_bins, dtype=float)
    if args.balance_alpha > 0 and args.balance_max_weight > 1 and active.any():
        mean_mass = bin_mass[active].mean()
        bin_weight[active] = (mean_mass / bin_mass[active]) ** args.balance_alpha
        normalized = bin_weight[balance_bin]
        normalized /= normalized.mean()
        lower = 1.0 / args.balance_max_weight
        upper = args.balance_max_weight
        upper_shrink = (
            (upper - 1.0) / (normalized.max() - 1.0)
            if normalized.max() > 1.0
            else 1.0
        )
        lower_shrink = (
            (1.0 - lower) / (1.0 - normalized.min())
            if normalized.min() < 1.0
            else 1.0
        )
        shrink = min(1.0, upper_shrink, lower_shrink)
        balance_weight = 1.0 + shrink * (normalized - 1.0)
    else:
        balance_weight = np.ones(len(frame), dtype=float)
    frame["balanced_bernoulli"] = gap * balance_weight
    frame["balanced_bernoulli_weight"] = balance_weight
    frame["geometry"] = advantage.abs()
    frame["sure"] = advantage.abs() * one_minus_p * (1.0 + args.sure_alpha * one_minus_p)
    frame["probability_bin"] = np.minimum(9, np.maximum(0, (student_prob * 10).astype(int)))

    grouped = frame.groupby("probability_bin")
    counts = grouped.size().reindex(range(10), fill_value=0)
    means = {
        key: grouped[key].mean().reindex(range(10), fill_value=0.0).astype(float).to_numpy()
        for key in METHODS
    }

    rows: list[dict[str, float | int | str]] = []
    for index, label in enumerate(BIN_LABELS):
        row: dict[str, float | int | str] = {
            "probability_bin": label,
            "token_count": int(counts.iloc[index]),
            "token_share_percent": float(100.0 * counts.iloc[index] / counts.sum()),
        }
        for key in METHODS:
            row[f"{key}_mean_gradient_proxy"] = float(means[key][index])
        rows.append(row)

    csv_path = args.output_dir / "average_gradient_by_probability.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "input": str(args.input),
        "teacher_prefix": prefix,
        "sure_alpha": args.sure_alpha,
        "balance_alpha": args.balance_alpha,
        "balance_bins": args.balance_bins,
        "balance_max_weight": args.balance_max_weight,
        "balanced_weight_mean": float(balance_weight.mean()),
        "balanced_weight_min": float(balance_weight.min()),
        "balanced_weight_max": float(balance_weight.max()),
        "num_tokens": int(len(frame)),
        "definitions": {
            "vanilla": "abs(log pT - log pS) * (1 - pS)",
            "bernoulli": "abs(pT - pS)",
            "balanced_bernoulli": (
                "abs(pT - pS) * detached probability-bin weight; alpha=0.5, "
                "valid-token mean weight=1, symmetric bound=[0.2, 5]"
            ),
            "geometry": "abs(log pT - log pS)",
            "sure": "abs(log pT - log pS) * (1 - pS) * (1 + alpha * (1 - pS))",
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
