#!/usr/bin/env python3
"""Summarize a fixed student-rollout / teacher-score probe without plotting deps."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
from pathlib import Path
from typing import Callable, Iterable

import torch

from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--student-label", default="DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--teacher-label", default="JustRL-DeepSeek-1.5B")
    return parser.parse_args()


def quantile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def describe(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else float("nan"),
        "median": quantile(values, 0.5),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values) if values else float("nan"),
        "p01": quantile(values, 0.01),
        "p05": quantile(values, 0.05),
        "p25": quantile(values, 0.25),
        "p75": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": max(values) if values else float("nan"),
    }


def reward_value(sample: Sample) -> float:
    reward = sample.reward
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "math", "accuracy"):
            if isinstance(reward.get(key), (int, float)):
                return float(reward[key])
    return 0.0


def histogram(values: Iterable[float], low: float, high: float, bins: int = 60) -> list[int]:
    if not high > low:
        high = low + 1.0
    counts = [0] * bins
    scale = bins / (high - low)
    for value in values:
        if not math.isfinite(value):
            continue
        index = min(bins - 1, max(0, int((min(high, max(low, value)) - low) * scale)))
        counts[index] += 1
    return counts


def fmt(value: float) -> str:
    magnitude = abs(value)
    if magnitude != 0 and (magnitude < 1e-3 or magnitude >= 1e4):
        return f"{value:.2e}"
    return f"{value:.4g}"


def svg_histogram(
    values: list[float],
    path: Path,
    title: str,
    xlabel: str,
    low: float,
    high: float,
    *,
    reference_zero: bool = False,
    annotation_values: list[float] | None = None,
) -> None:
    counts = histogram(values, low, high)
    total = sum(counts) or 1
    shares = [count / total for count in counts]
    width, height = 1200, 680
    left, right, top, bottom = 105, 45, 80, 105
    plot_width, plot_height = width - left - right, height - top - bottom
    bar_width = plot_width / len(counts)
    maximum = max(shares) or 1.0
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="22">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#222"/>',
    ]
    for tick in range(6):
        share = maximum * tick / 5
        y = top + plot_height * (1 - tick / 5)
        elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e3e3e3"/>')
        elements.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{100*share:.2f}%</text>')
    for index, share in enumerate(shares):
        bar_height = plot_height * share / maximum
        x = left + index * bar_width
        y = top + plot_height - bar_height
        elements.append(f'<rect x="{x+0.5:.1f}" y="{y:.1f}" width="{max(1.0, bar_width-1):.1f}" height="{bar_height:.1f}" fill="#4C78A8" opacity="0.88"/>')
    for tick in range(6):
        fraction = tick / 5
        value = low + fraction * (high - low)
        x = left + fraction * plot_width
        elements.append(f'<line x1="{x:.1f}" y1="{top + plot_height}" x2="{x:.1f}" y2="{top + plot_height + 6}" stroke="#222"/>')
        elements.append(f'<text x="{x:.1f}" y="{top + plot_height + 25}" text-anchor="middle" font-family="sans-serif" font-size="12">{fmt(value)}</text>')

    def vertical_line(value: float, color: str, label: str, y_offset: int) -> None:
        if not low <= value <= high:
            return
        x = left + (value - low) / (high - low) * plot_width
        elements.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_height}" stroke="{color}" stroke-width="2" stroke-dasharray="7,5"/>')
        elements.append(f'<text x="{x+6:.1f}" y="{top + y_offset}" font-family="sans-serif" font-size="12" fill="{color}">{html.escape(label)}</text>')

    stats_values = annotation_values if annotation_values is not None else values
    vertical_line(statistics.fmean(stats_values), "#E45756", f"mean={fmt(statistics.fmean(stats_values))}", 17)
    vertical_line(quantile(stats_values, 0.5), "#59A14F", f"median={fmt(quantile(stats_values, 0.5))}", 35)
    if reference_zero:
        vertical_line(0.0, "#222222", "zero", 53)
    elements.extend([
        f'<text x="28" y="{top + plot_height/2}" text-anchor="middle" transform="rotate(-90 28,{top + plot_height/2})" font-family="sans-serif" font-size="15">Share of tokens / trajectories</text>',
        f'<text x="{left + plot_width/2}" y="{height-25}" text-anchor="middle" font-family="sans-serif" font-size="15">{html.escape(xlabel)}</text>',
        '</svg>',
    ])
    path.write_text("\n".join(elements))


def safe_range(values: list[float], low_q: float = 0.005, high_q: float = 0.995, include_zero: bool = False) -> tuple[float, float]:
    low = quantile(values, low_q)
    high = quantile(values, high_q)
    if include_zero:
        low = min(low, 0.0)
        high = max(high, 0.0)
    if not high > low:
        padding = max(1.0, abs(low) * 0.1)
        low -= padding
        high += padding
    return low, high


def main() -> None:
    args = parse_args()
    source = args.probe_dir / "generated_base" / "rollout_data" / "eval_0.pt"
    payload = torch.load(source, map_location="cpu", weights_only=False)
    samples = [Sample.from_dict(item) if isinstance(item, dict) else item for item in payload["samples"]]

    student_probabilities: list[float] = []
    absolute_probability_gaps: list[float] = []
    relative_probability_gaps: list[float] = []
    advantages: list[float] = []
    sequence_rows: list[dict[str, float | int]] = []

    for ordinal, sample in enumerate(samples):
        scores = getattr(sample, "probe_scores", {}) or {}
        student_scores = scores["base"]["chosen_log_probs"]
        teacher_scores = scores["teacher"]["chosen_log_probs"]
        if len(student_scores) != len(teacher_scores):
            raise ValueError(f"score length mismatch for sample {sample.index}")
        current_advantages: list[float] = []
        current_absolute_gaps: list[float] = []
        current_relative_gaps: list[float] = []
        for student_logprob, teacher_logprob in zip(student_scores, teacher_scores, strict=True):
            student_logprob = float(student_logprob)
            teacher_logprob = float(teacher_logprob)
            if not (math.isfinite(student_logprob) and math.isfinite(teacher_logprob)):
                continue
            student_probability = math.exp(student_logprob)
            teacher_probability = math.exp(teacher_logprob)
            absolute_gap = abs(teacher_probability - student_probability)
            relative_gap = absolute_gap / max(student_probability, 1e-12)
            advantage = teacher_logprob - student_logprob
            student_probabilities.append(student_probability)
            absolute_probability_gaps.append(absolute_gap)
            relative_probability_gaps.append(relative_gap)
            advantages.append(advantage)
            current_absolute_gaps.append(absolute_gap)
            current_relative_gaps.append(relative_gap)
            current_advantages.append(advantage)
        if not current_advantages:
            continue
        sequence_rows.append({
            "ordinal": ordinal,
            "sample_index": int(sample.index),
            "reward": reward_value(sample),
            "response_tokens": len(current_advantages),
            "advantage_mean": statistics.fmean(current_advantages),
            "advantage_sum": sum(current_advantages),
            "advantage_abs_mean": statistics.fmean(abs(value) for value in current_advantages),
            "absolute_probability_gap_mean": statistics.fmean(current_absolute_gaps),
            "relative_probability_gap_mean": statistics.fmean(current_relative_gaps),
        })

    if not advantages:
        raise ValueError(f"no finite probe scores found in {source}")

    output_dir = args.probe_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_csv = output_dir / "per_sequence_statistics.csv"
    with sequence_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sequence_rows[0]))
        writer.writeheader()
        writer.writerows(sequence_rows)

    student_log10 = [math.log10(max(value, 1e-12)) for value in student_probabilities]
    relative_log10 = [math.log10(1.0 + value) for value in relative_probability_gaps]
    sequence_means = [float(row["advantage_mean"]) for row in sequence_rows]
    sequence_sums = [float(row["advantage_sum"]) for row in sequence_rows]

    svg_histogram(
        student_log10,
        output_dir / "01_student_probability_distribution.svg",
        f"Student sampled-token probability — {args.student_label}",
        "log10 p_student(sampled token)",
        -12.0,
        0.0,
    )
    gap_high = max(1e-6, quantile(absolute_probability_gaps, 0.995))
    svg_histogram(
        absolute_probability_gaps,
        output_dir / "02_absolute_probability_gap.svg",
        f"Absolute probability gap — {args.student_label} vs {args.teacher_label}",
        "|p_teacher - p_student| (values above p99.5 clipped)",
        0.0,
        gap_high,
    )
    relative_high = max(1e-6, quantile(relative_log10, 0.995))
    svg_histogram(
        relative_log10,
        output_dir / "03_relative_probability_gap.svg",
        f"Relative probability gap — {args.student_label} vs {args.teacher_label}",
        "log10(1 + |p_teacher-p_student| / max(p_student, 1e-12)) (p99.5 clipped)",
        0.0,
        relative_high,
        annotation_values=relative_log10,
    )
    advantage_low, advantage_high = safe_range(advantages, include_zero=True)
    svg_histogram(
        advantages,
        output_dir / "04_token_advantage_distribution.svg",
        f"Token OPD advantage — {args.teacher_label} minus {args.student_label}",
        "A = log p_teacher - log p_student (tails clipped at p0.5/p99.5)",
        advantage_low,
        advantage_high,
        reference_zero=True,
    )
    mean_low, mean_high = safe_range(sequence_means, low_q=0.0, high_q=1.0, include_zero=True)
    svg_histogram(
        sequence_means,
        output_dir / "05_sequence_mean_advantage.svg",
        "Per-trajectory mean OPD advantage",
        "mean_t(log p_teacher - log p_student)",
        mean_low,
        mean_high,
        reference_zero=True,
    )
    sum_low, sum_high = safe_range(sequence_sums, low_q=0.0, high_q=1.0, include_zero=True)
    svg_histogram(
        sequence_sums,
        output_dir / "06_sequence_sum_advantage.svg",
        "Per-trajectory sum of OPD advantages",
        "sum_t(log p_teacher - log p_student)",
        sum_low,
        sum_high,
        reference_zero=True,
    )

    summary = {
        "student": args.student_label,
        "teacher": args.teacher_label,
        "source": str(source),
        "num_trajectories": len(sequence_rows),
        "num_tokens": len(advantages),
        "rollout_accuracy": statistics.fmean(float(row["reward"]) for row in sequence_rows),
        "definitions": {
            "absolute_probability_gap": "|p_teacher - p_student|",
            "relative_probability_gap": "|p_teacher-p_student| / max(p_student, 1e-12)",
            "advantage": "log(p_teacher) - log(p_student)",
        },
        "student_probability": describe(student_probabilities),
        "absolute_probability_gap": describe(absolute_probability_gaps),
        "relative_probability_gap": describe(relative_probability_gaps),
        "token_advantage": describe(advantages),
        "sequence_mean_advantage": describe(sequence_means),
        "sequence_sum_advantage": describe(sequence_sums),
        "teacher_higher_token_probability_fraction": sum(value > 0 for value in advantages) / len(advantages),
        "student_higher_token_probability_fraction": sum(value < 0 for value in advantages) / len(advantages),
        "zero_advantage_fraction": sum(value == 0 for value in advantages) / len(advantages),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    lines = [
        "# Student / teacher probability and advantage probe",
        "",
        f"- Student: `{args.student_label}`",
        f"- Teacher: `{args.teacher_label}`",
        f"- Fixed student-generated trajectories: {len(sequence_rows)}",
        f"- Scored response tokens: {len(advantages)}",
        f"- Rollout accuracy: {summary['rollout_accuracy']:.6f}",
        "",
        "| quantity | mean | median | p05 | p95 | min | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in (
        "student_probability",
        "absolute_probability_gap",
        "relative_probability_gap",
        "token_advantage",
        "sequence_mean_advantage",
        "sequence_sum_advantage",
    ):
        item = summary[key]
        lines.append(
            f"| {key} | {item['mean']:.6g} | {item['median']:.6g} | {item['p05']:.6g} | "
            f"{item['p95']:.6g} | {item['min']:.6g} | {item['max']:.6g} |"
        )
    lines.extend([
        "",
        f"- Teacher-higher token fraction: {summary['teacher_higher_token_probability_fraction']:.6f}",
        f"- Student-higher token fraction: {summary['student_higher_token_probability_fraction']:.6f}",
        "- Relative gap is `|pT-pS| / max(pS, 1e-12)`; its plot uses `log10(1+gap)`.",
        "- Sequence mean/sum use response tokens only and do not length-normalize the sum.",
        "",
        "The `analysis/` directory contains six SVG figures, `summary.json`, and `per_sequence_statistics.csv`.",
        "",
    ])
    (output_dir / "summary.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
