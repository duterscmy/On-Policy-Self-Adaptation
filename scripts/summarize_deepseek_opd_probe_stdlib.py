#!/usr/bin/env python3
"""Dependency-light DeepSeek OPD probe summary with CSV/JSON/Markdown/SVG."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from slime.utils.types import Sample


BIN_MIN = -12.0
BIN_WIDTH = 0.5
NUM_BINS = 24


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-dir", type=Path, required=True)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return [Sample.from_dict(item) if isinstance(item, dict) else item for item in payload["samples"]]


def sample_key(sample: Sample) -> tuple[int, tuple[int, ...]]:
    return int(sample.index), tuple(int(value) for value in sample.tokens)


def merge_step99(samples: list[Sample], rescored: list[Sample]) -> None:
    rescored_by_key = {sample_key(sample): sample for sample in rescored}
    for sample in samples:
        peer = rescored_by_key.get(sample_key(sample))
        if peer is None:
            raise ValueError(f"Missing step99 rescore for sample {sample.index}")
        peer_scores = getattr(peer, "probe_scores", {}) or {}
        scores = dict(getattr(sample, "probe_scores", {}) or {})
        scores["step99"] = peer_scores["step99"]
        sample.probe_scores = scores


def reward_value(sample: Sample) -> float:
    reward = sample.reward
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "math", "accuracy"):
            if isinstance(reward.get(key), (int, float)):
                return float(reward[key])
    return 0.0


def collect_pair(samples: list[Sample], comparator: str) -> dict[str, list[float]]:
    output = {
        "student_logprob": [],
        "comparator_logprob": [],
        "student_probability": [],
        "comparator_probability": [],
        "gap_signed": [],
        "gap_abs": [],
        "probability_gap_abs": [],
        "gradient_proxy_abs": [],
    }
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        student_values = scores["base"]["chosen_log_probs"]
        comparator_values = scores[comparator]["chosen_log_probs"]
        if len(student_values) != len(comparator_values):
            raise ValueError(f"Score length mismatch for sample {sample.index}")
        for student_logprob, comparator_logprob in zip(student_values, comparator_values, strict=True):
            student_logprob = float(student_logprob)
            comparator_logprob = float(comparator_logprob)
            if not (math.isfinite(student_logprob) and math.isfinite(comparator_logprob)):
                continue
            student_probability = math.exp(student_logprob)
            comparator_probability = math.exp(comparator_logprob)
            gap = comparator_logprob - student_logprob
            output["student_logprob"].append(student_logprob)
            output["comparator_logprob"].append(comparator_logprob)
            output["student_probability"].append(student_probability)
            output["comparator_probability"].append(comparator_probability)
            output["gap_signed"].append(gap)
            output["gap_abs"].append(abs(gap))
            output["probability_gap_abs"].append(abs(comparator_probability - student_probability))
            output["gradient_proxy_abs"].append(abs(gap) * (1.0 - student_probability))
    return output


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


def finite_mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def scalar_summary(values: dict[str, list[float]]) -> dict[str, Any]:
    gaps = values["gap_abs"]
    gradients = values["gradient_proxy_abs"]
    high = [probability > 0.5 for probability in values["student_probability"]]
    gradient_total = sum(gradients)
    summary: dict[str, Any] = {
        "num_tokens": len(gaps),
        "student_probability_mean": finite_mean(values["student_probability"]),
        "student_probability_median": quantile(values["student_probability"], 0.5),
        "comparator_probability_mean": finite_mean(values["comparator_probability"]),
        "comparator_probability_median": quantile(values["comparator_probability"], 0.5),
        "gap_signed_mean": finite_mean(values["gap_signed"]),
        "gap_signed_median": quantile(values["gap_signed"], 0.5),
        "gap_abs_mean": finite_mean(gaps),
        "gap_abs_median": quantile(gaps, 0.5),
        "gap_abs_p90": quantile(gaps, 0.9),
        "probability_gap_abs_mean": finite_mean(values["probability_gap_abs"]),
        "probability_gap_abs_median": quantile(values["probability_gap_abs"], 0.5),
        "gradient_proxy_abs_mean": finite_mean(gradients),
        "gradient_proxy_abs_median": quantile(gradients, 0.5),
        "comparator_higher_probability_fraction": sum(value > 0 for value in values["gap_signed"]) / len(gaps),
        "student_higher_probability_fraction": sum(value < 0 for value in values["gap_signed"]) / len(gaps),
        "high_confidence_token_fraction": sum(high) / len(high),
        "high_confidence_gradient_mass_fraction": (
            sum(gradient for gradient, selected in zip(gradients, high, strict=True) if selected) / gradient_total
            if gradient_total else 0.0
        ),
    }
    for threshold in (0.1, 0.25, 0.5, 1.0):
        summary[f"gap_abs_le_{threshold:g}_fraction"] = sum(value <= threshold for value in gaps) / len(gaps)
    return summary


def bin_index(logprob: float) -> int:
    clipped = min(-1e-12, max(BIN_MIN, logprob))
    return min(NUM_BINS - 1, max(0, int((clipped - BIN_MIN) / BIN_WIDTH)))


def binned_summary(values: dict[str, list[float]]) -> list[dict[str, Any]]:
    buckets = [
        {"probability_gap_abs": [], "gap_abs": [], "gradient_proxy_abs": []}
        for _ in range(NUM_BINS)
    ]
    for index, logprob in enumerate(values["student_logprob"]):
        bucket = buckets[bin_index(logprob)]
        for key in bucket:
            bucket[key].append(values[key][index])
    gradient_total = sum(values["gradient_proxy_abs"])
    token_total = len(values["student_logprob"])
    rows: list[dict[str, Any]] = []
    for index, bucket in enumerate(buckets):
        lower = BIN_MIN + index * BIN_WIDTH
        upper = lower + BIN_WIDTH
        gradients = bucket["gradient_proxy_abs"]
        row: dict[str, Any] = {
            "bin_index": index,
            "bin_label": f"({lower:.1f}, {upper:.1f}]",
            "count": len(gradients),
            "token_share": len(gradients) / token_total,
            "gradient_mass_share": sum(gradients) / gradient_total if gradient_total else 0.0,
        }
        for key in ("probability_gap_abs", "gap_abs", "gradient_proxy_abs"):
            current = bucket[key]
            row[f"{key}_mean"] = finite_mean(current)
            row[f"{key}_median"] = quantile(current, 0.5)
            row[f"{key}_q25"] = quantile(current, 0.25)
            row[f"{key}_q75"] = quantile(current, 0.75)
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg_chart(
    rows: list[dict[str, Any]],
    metric: str,
    line_metric: str | None,
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    width, height = 1200, 650
    left, right, top, bottom = 95, 85, 65, 125
    plot_width, plot_height = width - left - right, height - top - bottom
    metric_values = [float(row[metric]) if math.isfinite(float(row[metric])) else 0.0 for row in rows]
    line_values = [float(row[line_metric]) for row in rows] if line_metric else []
    metric_max = max(metric_values) or 1.0
    line_max = max(line_values) or 1.0 if line_values else 1.0
    step = plot_width / len(rows)
    bar_width = step * 0.72
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#222"/>',
    ]
    for tick in range(6):
        value = metric_max * tick / 5
        y = top + plot_height * (1 - tick / 5)
        elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#ddd"/>')
        elements.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.3g}</text>')
    points = []
    for index, (row, value) in enumerate(zip(rows, metric_values, strict=True)):
        x = left + index * step + (step - bar_width) / 2
        bar_height = plot_height * value / metric_max
        y = top + plot_height - bar_height
        elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#4C78A8" opacity="0.82"/>')
        if index % 2 == 0:
            elements.append(f'<text x="{x + bar_width/2:.1f}" y="{top + plot_height + 18}" text-anchor="end" transform="rotate(-45 {x + bar_width/2:.1f},{top + plot_height + 18})" font-family="sans-serif" font-size="10">{html.escape(row["bin_label"])}</text>')
        if line_values:
            line_y = top + plot_height * (1 - line_values[index] / line_max)
            points.append(f"{x + bar_width/2:.1f},{line_y:.1f}")
    if points:
        elements.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#E45756" stroke-width="3"/>')
        for tick in range(6):
            value = line_max * tick / 5
            y = top + plot_height * (1 - tick / 5)
            elements.append(f'<text x="{left + plot_width + 10}" y="{y+4:.1f}" font-family="sans-serif" font-size="12" fill="#E45756">{100*value:.2f}%</text>')
    elements.extend([
        f'<text x="24" y="{top + plot_height/2}" text-anchor="middle" transform="rotate(-90 24,{top + plot_height/2})" font-family="sans-serif" font-size="14">{html.escape(ylabel)}</text>',
        f'<text x="{left + plot_width/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="14">Student0 sampled-token log-probability bin</text>',
        '</svg>',
    ])
    path.write_text("\n".join(elements))


def write_plots(rows: list[dict[str, Any]], output_dir: Path, pair_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_chart(rows, "token_share", None, f"Student0 sampled-token log-probability distribution — {pair_name}", "Share of sampled tokens", output_dir / "01_student_logprob_distribution.svg")
    svg_chart(rows, "probability_gap_abs_median", "token_share", f"Absolute probability disagreement — {pair_name}", "Median absolute probability gap", output_dir / "02_absolute_probability_gap.svg")
    svg_chart(rows, "gap_abs_median", "token_share", f"Absolute log-ratio gap — {pair_name}", "Median absolute log-probability gap", output_dir / "03_logratio_gap.svg")
    svg_chart(rows, "gradient_proxy_abs_median", "gradient_mass_share", f"Vanilla OPD gradient proxy — {pair_name}", "Median |gap|(1-p0)", output_dir / "04_gradient_signal.svg")


def direction_summary(samples: list[Sample]) -> dict[str, Any]:
    teacher_direction: list[float] = []
    training_change: list[float] = []
    final_teacher_gap: list[float] = []
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        for base, teacher, step99 in zip(
            scores["base"]["chosen_log_probs"],
            scores["teacher"]["chosen_log_probs"],
            scores["step99"]["chosen_log_probs"],
            strict=True,
        ):
            base, teacher, step99 = float(base), float(teacher), float(step99)
            teacher_direction.append(teacher - base)
            training_change.append(step99 - base)
            final_teacher_gap.append(abs(teacher - step99))
    initial_gap = [abs(value) for value in teacher_direction]
    nonzero = [(a, b) for a, b in zip(teacher_direction, training_change, strict=True) if a != 0 and b != 0]
    dot = sum(a * b for a, b in zip(teacher_direction, training_change, strict=True))
    denominator = math.sqrt(sum(a * a for a in teacher_direction) * sum(b * b for b in training_change))
    return {
        "num_tokens": len(initial_gap),
        "direction_agreement_fraction": sum((a > 0) == (b > 0) for a, b in nonzero) / len(nonzero),
        "direction_cosine": dot / denominator if denominator else None,
        "initial_teacher_gap_abs_mean": finite_mean(initial_gap),
        "step99_teacher_gap_abs_mean": finite_mean(final_teacher_gap),
        "initial_teacher_gap_abs_median": quantile(initial_gap, 0.5),
        "step99_teacher_gap_abs_median": quantile(final_teacher_gap, 0.5),
        "gap_shrunk_token_fraction": sum(final < initial for final, initial in zip(final_teacher_gap, initial_gap, strict=True)) / len(initial_gap),
    }


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# DeepSeek-R1-Distill Vanilla OPD probability/advantage probe",
        "",
        "All comparisons use the same 120 AIME24 trajectories generated by the untrained student0.",
        "",
        "| comparison | tokens | median p0 | median pOther | median |gap| | mean |gap| | median |Δp| | |gap|≤0.25 | high-p token share | high-p signal mass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in summary["pairs"].items():
        lines.append("| " + " | ".join([
            label,
            fmt(item["num_tokens"]),
            fmt(item["student_probability_median"]),
            fmt(item["comparator_probability_median"]),
            fmt(item["gap_abs_median"]),
            fmt(item["gap_abs_mean"]),
            fmt(item["probability_gap_abs_median"]),
            fmt(item["gap_abs_le_0.25_fraction"]),
            fmt(item["high_confidence_token_fraction"]),
            fmt(item["high_confidence_gradient_mass_fraction"]),
        ]) + " |")
    direction = summary["training_direction"]
    lines.extend([
        "",
        "## Did step99 move toward the teacher?",
        "",
        f"- Direction agreement fraction: {fmt(direction['direction_agreement_fraction'])}",
        f"- Direction cosine: {fmt(direction['direction_cosine'])}",
        f"- Tokens whose teacher gap shrank: {fmt(direction['gap_shrunk_token_fraction'])}",
        f"- Mean |teacher-student| gap: {fmt(direction['initial_teacher_gap_abs_mean'])} → {fmt(direction['step99_teacher_gap_abs_mean'])}",
        f"- Median |teacher-student| gap: {fmt(direction['initial_teacher_gap_abs_median'])} → {fmt(direction['step99_teacher_gap_abs_median'])}",
        "",
        "Each comparison directory contains the four Qwen-style SVG plots and `binned_statistics.csv`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    samples = load_samples(args.probe_dir / "generated_base" / "rollout_data" / "eval_0.pt")
    merge_step99(samples, load_samples(args.probe_dir / "cross_base_scored_by_step99.pt"))
    output_dir = args.probe_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"pairs": {}}
    for comparator, pair_name in (("teacher", "student0_vs_teacher"), ("step99", "student0_vs_step99")):
        values = collect_pair(samples, comparator)
        summary["pairs"][pair_name] = scalar_summary(values)
        rows = binned_summary(values)
        pair_dir = output_dir / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)
        write_csv(rows, pair_dir / "binned_statistics.csv")
        write_plots(rows, pair_dir, pair_name.replace("_", " "))
    summary["training_direction"] = direction_summary(samples)
    summary["rollout"] = {
        "num_samples": len(samples),
        "accuracy": finite_mean([reward_value(sample) for sample in samples]),
        "response_tokens_mean": finite_mean([int(sample.response_length) for sample in samples]),
        "response_tokens_median": quantile([int(sample.response_length) for sample in samples], 0.5),
        "truncated_samples": sum(str(getattr(sample.status, "value", sample.status)) == "truncated" for sample in samples),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report = markdown_report(summary)
    (output_dir / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
