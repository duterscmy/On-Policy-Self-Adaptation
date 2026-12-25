#!/usr/bin/env python3
"""Reproduce the five student-probability-binned OPD probe figures.

This script intentionally avoids matplotlib/pandas so it can run in the
validated OPSA runtime without adding packages.  All statistics use response
tokens from the fixed student rollouts and their paired student/teacher
chosen-token log probabilities.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import torch

from slime.utils.types import Sample


BIN_EDGES = [index / 10 for index in range(11)]
BIN_LABELS = [f"{BIN_EDGES[index]:.1f}-{BIN_EDGES[index + 1]:.1f}" for index in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--student-label", default="DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--teacher-label", default="JustRL-DeepSeek-1.5B")
    return parser.parse_args()


def probability_bin(probability: float) -> int:
    """Map p in [0, 1] to 0.1-wide bins, with p=1 in the last bin."""
    return min(9, max(0, int(probability * 10)))


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    scale = 10**exponent
    normalized = value / scale
    for candidate in (1.0, 2.0, 2.5, 4.0, 5.0, 6.0, 8.0, 10.0):
        if normalized <= candidate:
            return candidate * scale
    return 10.0 * scale


def format_tick(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def svg_bar_chart(
    values: list[float],
    path: Path,
    *,
    title: str,
    ylabel: str,
    xlabel: str = "Student sampled-token probability pS(y_t)",
    signed: bool = False,
) -> None:
    width, height = 1500, 820
    left, right, top, bottom = 145, 45, 85, 190
    plot_width, plot_height = width - left - right, height - top - bottom
    bar_slot = plot_width / len(values)
    bar_width = bar_slot * 0.78

    if signed:
        lower = min(0.0, min(values))
        upper = max(0.0, max(values))
        padding = max(upper - lower, 1e-9) * 0.08
        lower = min(0.0, lower - padding)
        upper = max(0.0, upper + padding)
    else:
        lower = 0.0
        upper = nice_ceiling(max(values) * 1.08)
    if not upper > lower:
        upper = lower + 1.0

    def y_position(value: float) -> float:
        return top + (upper - value) / (upper - lower) * plot_height

    baseline = y_position(0.0)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="42" text-anchor="middle" font-family="sans-serif" font-size="28">{html.escape(title)}</text>',
    ]

    for tick_index in range(6):
        value = lower + (upper - lower) * tick_index / 5
        y = y_position(value)
        elements.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd"/>',
            f'<text x="{left - 15}" y="{y + 5:.2f}" text-anchor="end" font-family="sans-serif" font-size="17">{html.escape(format_tick(value))}</text>',
        ])

    for index, value in enumerate(values):
        x = left + index * bar_slot + (bar_slot - bar_width) / 2
        value_y = y_position(value)
        y = min(value_y, baseline)
        bar_height = max(1.0, abs(value_y - baseline))
        elements.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="#0B7DB7"/>'
        )

    zero_width = 2 if signed else 1
    elements.extend([
        f'<line x1="{left}" y1="{baseline:.2f}" x2="{left + plot_width}" y2="{baseline:.2f}" stroke="#333333" stroke-width="{zero_width}"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#333333" stroke-width="1.5"/>',
    ])

    for index, label in enumerate(BIN_LABELS):
        x = left + (index + 0.5) * bar_slot
        y = top + plot_height + 28
        elements.extend([
            f'<line x1="{x:.2f}" y1="{top + plot_height}" x2="{x:.2f}" y2="{top + plot_height + 7}" stroke="#333333"/>',
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="end" transform="rotate(-35 {x:.2f},{y:.2f})" font-family="sans-serif" font-size="17">{label}</text>',
        ])

    elements.extend([
        f'<text x="34" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 34,{top + plot_height / 2})" font-family="sans-serif" font-size="20">{html.escape(ylabel)}</text>',
        f'<text x="{left + plot_width / 2}" y="{height - 25}" text-anchor="middle" font-family="sans-serif" font-size="20">{html.escape(xlabel)}</text>',
        '</svg>',
    ])
    path.write_text("\n".join(elements))


def main() -> None:
    args = parse_args()
    source = args.probe_dir / "generated_base" / "rollout_data" / "eval_0.pt"
    payload = torch.load(source, map_location="cpu", weights_only=False)
    samples = [Sample.from_dict(item) if isinstance(item, dict) else item for item in payload["samples"]]

    counts = [0] * 10
    signed_probability_diff_sums = [0.0] * 10
    absolute_logratio_sums = [0.0] * 10
    gradient_proxy_sums = [0.0] * 10

    trajectory_count = 0
    token_count = 0
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        student_scores = scores["base"]["chosen_log_probs"]
        teacher_scores = scores["teacher"]["chosen_log_probs"]
        if len(student_scores) != len(teacher_scores):
            raise ValueError(f"score length mismatch for sample {sample.index}")
        trajectory_count += 1
        for student_logprob, teacher_logprob in zip(student_scores, teacher_scores, strict=True):
            student_logprob = finite_or_none(float(student_logprob))
            teacher_logprob = finite_or_none(float(teacher_logprob))
            if student_logprob is None or teacher_logprob is None:
                continue
            student_probability = min(1.0, max(0.0, math.exp(student_logprob)))
            teacher_probability = min(1.0, max(0.0, math.exp(teacher_logprob)))
            advantage = teacher_logprob - student_logprob
            gradient_proxy = abs(advantage) * (1.0 - student_probability)
            bin_index = probability_bin(student_probability)
            counts[bin_index] += 1
            signed_probability_diff_sums[bin_index] += teacher_probability - student_probability
            absolute_logratio_sums[bin_index] += abs(advantage)
            gradient_proxy_sums[bin_index] += gradient_proxy
            token_count += 1

    if token_count == 0:
        raise ValueError(f"no finite paired token scores found in {source}")

    token_shares = [100.0 * count / token_count for count in counts]
    signed_probability_diff_means = [
        total / count if count else 0.0
        for total, count in zip(signed_probability_diff_sums, counts, strict=True)
    ]
    absolute_logratio_means = [
        total / count if count else 0.0
        for total, count in zip(absolute_logratio_sums, counts, strict=True)
    ]
    gradient_proxy_means = [
        total / count if count else 0.0
        for total, count in zip(gradient_proxy_sums, counts, strict=True)
    ]
    total_gradient_proxy = sum(gradient_proxy_sums)
    gradient_proxy_mass_shares = [
        100.0 * total / total_gradient_proxy if total_gradient_proxy else 0.0
        for total in gradient_proxy_sums
    ]

    output_dir = args.probe_dir / "analysis" / "probability_bins"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, label in enumerate(BIN_LABELS):
        rows.append({
            "probability_bin": label,
            "count": counts[index],
            "token_share_percent": token_shares[index],
            "signed_probability_difference_mean": signed_probability_diff_means[index],
            "absolute_logratio_mean": absolute_logratio_means[index],
            "gradient_proxy_mean": gradient_proxy_means[index],
            "gradient_proxy_mass_share_percent": gradient_proxy_mass_shares[index],
        })

    with (output_dir / "binned_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "student": args.student_label,
        "teacher": args.teacher_label,
        "source": str(source),
        "num_trajectories": trajectory_count,
        "num_tokens": token_count,
        "binning": "ten fixed pS bins: [0.0,0.1), ..., [0.8,0.9), [0.9,1.0]",
        "definitions": {
            "signed_probability_difference_mean": "mean(pT(y_t) - pS(y_t))",
            "absolute_logratio_mean": "mean(|log pT(y_t) - log pS(y_t)|)",
            "gradient_proxy_mean": "mean(|log pT(y_t) - log pS(y_t)| * (1 - pS(y_t)))",
            "gradient_proxy_mass_share_percent": "100 * bin sum of gradient proxy / all-token sum",
        },
        "bins": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    markdown = [
        "# Student-probability-binned OPD probe",
        "",
        f"- Student: `{args.student_label}`",
        f"- Teacher: `{args.teacher_label}`",
        f"- Fixed student-generated trajectories: {trajectory_count}",
        f"- Paired response tokens: {token_count}",
        "",
        "| pS bin | token share (%) | mean(pT-pS) | mean abs(log pT-log pS) | mean gradient proxy | gradient mass (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['probability_bin']} | {row['token_share_percent']:.4f} | "
            f"{row['signed_probability_difference_mean']:.6f} | {row['absolute_logratio_mean']:.6f} | "
            f"{row['gradient_proxy_mean']:.6f} | {row['gradient_proxy_mass_share_percent']:.4f} |"
        )
    markdown.extend([
        "",
        "The five SVG files reproduce the original probability-bin analysis; all plots use the same ten pS bins.",
        "",
    ])
    (output_dir / "summary.md").write_text("\n".join(markdown))

    svg_bar_chart(
        token_shares,
        output_dir / "01_student_probability_distribution.svg",
        title="Student sampled-token probability distribution",
        ylabel="Share of sampled tokens (%)",
    )
    svg_bar_chart(
        signed_probability_diff_means,
        output_dir / "02_signed_probability_difference.svg",
        title="Signed teacher-student probability difference",
        ylabel="Mean [pT(y_t) - pS(y_t)]",
        signed=True,
    )
    svg_bar_chart(
        absolute_logratio_means,
        output_dir / "03_opd_logratio_disagreement.svg",
        title="OPD log-ratio disagreement",
        ylabel="Mean |log pT(y_t) - log pS(y_t)|",
    )
    svg_bar_chart(
        gradient_proxy_means,
        output_dir / "04_gradient_proxy_intensity.svg",
        title="Per-token OPD gradient-proxy intensity",
        ylabel="Mean |A_t| (1 - pS(y_t))",
    )
    svg_bar_chart(
        gradient_proxy_mass_shares,
        output_dir / "05_gradient_proxy_mass.svg",
        title="Total OPD gradient-proxy mass by student probability",
        ylabel="Share of total gradient-proxy mass (%)",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
