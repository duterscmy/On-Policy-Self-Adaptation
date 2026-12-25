#!/usr/bin/env python3
"""Add SuRe and PowerOPD gradient-proxy distributions to Figure 2 data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-prefix", default="teacher4b")
    parser.add_argument("--sure-alpha", type=float, default=1.0)
    parser.add_argument("--power-alpha", type=float, default=5.0)
    return parser.parse_args()


def method_statistics(
    values: np.ndarray, probability_bin: np.ndarray, counts: np.ndarray
) -> dict[str, list[float] | float]:
    means = np.zeros(10, dtype=np.float64)
    for index in range(10):
        selected = values[probability_bin == index]
        means[index] = selected.mean() if len(selected) else 0.0
    raw_mass = counts * means
    raw_sum = raw_mass.sum()
    percentages = 100.0 * raw_mass / raw_sum if raw_sum else np.zeros_like(raw_mass)
    return {
        "mean_gradient_proxy": means.tolist(),
        "total_gradient_proxy_mass_raw": raw_mass.tolist(),
        "total_gradient_proxy_mass_percent": percentages.tolist(),
        "total_gradient_proxy_mass_raw_sum": float(raw_sum),
    }


def main() -> None:
    args = parse_args()
    if args.sure_alpha < 0:
        raise ValueError("--sure-alpha must be non-negative")
    if args.power_alpha <= 0:
        raise ValueError("--power-alpha must be positive")

    payload = json.loads(args.base_json.read_text(encoding="utf-8"))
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

    student_prob = frame["student_prob"].to_numpy(dtype=np.float64).clip(0.0, 1.0)
    teacher_prob = frame[f"{prefix}_prob"].to_numpy(dtype=np.float64).clip(0.0, 1.0)
    advantage = (
        frame[f"{prefix}_logprob"].to_numpy(dtype=np.float64)
        - frame["student_logprob"].to_numpy(dtype=np.float64)
    )
    one_minus_p = 1.0 - student_prob
    probability_bin = np.minimum(9, np.maximum(0, (student_prob * 10).astype(int)))
    counts = np.bincount(probability_bin, minlength=10).astype(np.float64)

    expected_counts = np.asarray(payload["token_count"], dtype=np.float64)
    if not np.array_equal(counts, expected_counts):
        raise RuntimeError(
            f"Token counts differ from base JSON: computed={counts.tolist()} "
            f"expected={expected_counts.tolist()}"
        )

    sure = np.abs(advantage) * one_minus_p * (1.0 + args.sure_alpha * one_minus_p)
    power_opd = (
        np.abs(np.power(teacher_prob, args.power_alpha) - np.power(student_prob, args.power_alpha))
        * one_minus_p
    )

    payload["title"] = "Six Loss Gradient Distribution"
    payload["description"] = (
        "Raw values for a 2x6 figure. Row 1 compares mean per-token gradient proxies; "
        "row 2 compares total gradient-proxy mass. Columns are Vanilla, SuRe, PowerOPD, "
        "Geometry-corrected, Bernoulli, and Balanced Bernoulli OPD."
    )
    method_order = [
        "vanilla",
        "sure",
        "power_opd",
        "geometry",
        "bernoulli",
        "balanced_bernoulli",
    ]
    payload["panel_layout"]["columns"] = method_order
    payload["definitions"]["sure"] = (
        "abs(A_t) * (1 - pS) * (1 + alpha * (1 - pS))"
    )
    payload["definitions"]["sure_parameters"] = {"alpha": args.sure_alpha}
    payload["definitions"]["power_opd"] = (
        "abs(pT**alpha - pS**alpha) * (1 - pS); the optional 1/alpha factor is omitted"
    )
    payload["definitions"]["power_opd_parameters"] = {"alpha": args.power_alpha}

    existing = payload["methods"]
    added = {
        "sure": method_statistics(sure, probability_bin, counts),
        "power_opd": method_statistics(power_opd, probability_bin, counts),
    }
    payload["methods"] = {
        method: added[method] if method in added else existing[method]
        for method in method_order
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "methods": method_order}, indent=2))


if __name__ == "__main__":
    main()
