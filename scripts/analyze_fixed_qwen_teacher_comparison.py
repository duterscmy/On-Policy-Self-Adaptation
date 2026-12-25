#!/usr/bin/env python3
"""Create probability-bin, gradient-mass, and correctness analyses for two Qwen teachers."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


BIN_LABELS = [f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)]
TEACHERS = {
    "teacher4b": "Qwen3-4B-Instruct-2507",
    "teacher8b": "Qwen3-8B",
}
COLORS = ["#2878B5", "#F28E2B", "#59A14F", "#E15759"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def nice_bound(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    scale = 10**exponent
    normalized = value / scale
    for candidate in (1, 2, 2.5, 4, 5, 6, 8, 10):
        if normalized <= candidate:
            return candidate * scale
    return 10 * scale


def format_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".") or "0"


def svg_line_chart(
    series: list[tuple[str, list[float]]],
    path: Path,
    *,
    title: str,
    ylabel: str,
    signed: bool = False,
) -> None:
    width, height = 1500, 800
    left, right, top, bottom = 150, 50, 105, 175
    plot_width, plot_height = width - left - right, height - top - bottom
    all_values = [value for _, values in series for value in values]
    if signed:
        lower, upper = min(0.0, min(all_values)), max(0.0, max(all_values))
        pad = max(upper - lower, 1e-9) * 0.08
        lower, upper = min(0.0, lower - pad), max(0.0, upper + pad)
    else:
        lower, upper = 0.0, nice_bound(max(all_values) * 1.08)
    if upper <= lower:
        upper = lower + 1.0

    number_of_bins = len(BIN_LABELS)

    def x_position(index: int) -> float:
        return left + index * plot_width / max(1, number_of_bins - 1)

    def y_position(value: float) -> float:
        return top + (upper - value) * plot_height / (upper - lower)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="42" text-anchor="middle" font-family="sans-serif" font-size="27">{html.escape(title)}</text>',
    ]
    legend_x = left
    for index, (name, _) in enumerate(series):
        x = legend_x + index * 360
        elements.extend(
            [
                f'<line x1="{x}" y1="72" x2="{x + 34}" y2="72" stroke="{COLORS[index]}" stroke-width="4"/>',
                f'<text x="{x + 45}" y="78" font-family="sans-serif" font-size="17">{html.escape(name)}</text>',
            ]
        )
    for tick in range(6):
        value = lower + (upper - lower) * tick / 5
        y = y_position(value)
        elements.extend(
            [
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd"/>',
                f'<text x="{left - 15}" y="{y + 6:.2f}" text-anchor="end" font-family="sans-serif" font-size="17">{html.escape(format_number(value))}</text>',
            ]
        )
    if signed:
        zero_y = y_position(0.0)
        elements.append(
            f'<line x1="{left}" y1="{zero_y:.2f}" x2="{left + plot_width}" y2="{zero_y:.2f}" stroke="#222222" stroke-width="2"/>'
        )
    for series_index, (_, values) in enumerate(series):
        points = " ".join(f"{x_position(i):.2f},{y_position(value):.2f}" for i, value in enumerate(values))
        elements.append(
            f'<polyline points="{points}" fill="none" stroke="{COLORS[series_index]}" stroke-width="4"/>'
        )
        for i, value in enumerate(values):
            elements.append(
                f'<circle cx="{x_position(i):.2f}" cy="{y_position(value):.2f}" r="5" fill="{COLORS[series_index]}"/>'
            )
    if number_of_bins <= 12:
        tick_indices = list(range(number_of_bins))
    else:
        tick_indices = sorted(set(round(index * (number_of_bins - 1) / 9) for index in range(10)))
    for index in tick_indices:
        label = BIN_LABELS[index]
        x = x_position(index)
        elements.extend(
            [
                f'<line x1="{x:.2f}" y1="{top + plot_height}" x2="{x:.2f}" y2="{top + plot_height + 7}" stroke="#333333"/>',
                f'<text x="{x:.2f}" y="{top + plot_height + 33}" text-anchor="middle" font-family="sans-serif" font-size="16">{label}</text>',
            ]
        )
    elements.extend(
        [
            f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#333333"/>',
            f'<text x="34" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 34,{top + plot_height / 2})" font-family="sans-serif" font-size="20">{html.escape(ylabel)}</text>',
            f'<text x="{left + plot_width / 2}" y="{height - 34}" text-anchor="middle" font-family="sans-serif" font-size="20">Student sampled-token probability pS(y_t)</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(elements))


def svg_grouped_bars(
    groups: list[str],
    series: list[tuple[str, list[float]]],
    path: Path,
    *,
    title: str,
    ylabel: str,
    annotations: list[str] | None = None,
) -> None:
    width, height = 1400, 800
    left, right, top, bottom = 150, 50, 115, 150
    plot_width, plot_height = width - left - right, height - top - bottom
    upper = nice_bound(max(value for _, values in series for value in values) * 1.12)
    slot = plot_width / len(groups)
    bar_width = slot * 0.70 / len(series)

    def y_position(value: float) -> float:
        return top + (upper - value) * plot_height / upper

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="42" text-anchor="middle" font-family="sans-serif" font-size="27">{html.escape(title)}</text>',
    ]
    for index, (name, _) in enumerate(series):
        x = left + index * 360
        elements.extend(
            [
                f'<rect x="{x}" y="65" width="24" height="16" fill="{COLORS[index]}"/>',
                f'<text x="{x + 35}" y="80" font-family="sans-serif" font-size="17">{html.escape(name)}</text>',
            ]
        )
    for tick in range(6):
        value = upper * tick / 5
        y = y_position(value)
        elements.extend(
            [
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd"/>',
                f'<text x="{left - 15}" y="{y + 6:.2f}" text-anchor="end" font-family="sans-serif" font-size="17">{format_number(value)}</text>',
            ]
        )
    for group_index, group in enumerate(groups):
        group_left = left + group_index * slot + slot * 0.15
        for series_index, (_, values) in enumerate(series):
            value = values[group_index]
            x = group_left + series_index * bar_width
            y = y_position(value)
            elements.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width * 0.9:.2f}" height="{top + plot_height - y:.2f}" fill="{COLORS[series_index]}"/>'
            )
        center = left + (group_index + 0.5) * slot
        elements.append(
            f'<text x="{center:.2f}" y="{top + plot_height + 35}" text-anchor="middle" font-family="sans-serif" font-size="18">{html.escape(group)}</text>'
        )
    if annotations:
        for index, annotation in enumerate(annotations):
            elements.append(
                f'<text x="{left}" y="{height - 55 + index * 22}" font-family="sans-serif" font-size="17">{html.escape(annotation)}</text>'
            )
    elements.extend(
        [
            f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#333333"/>',
            f'<text x="34" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 34,{top + plot_height / 2})" font-family="sans-serif" font-size="20">{html.escape(ylabel)}</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(elements))


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    cursor = 0
    while cursor < len(scores):
        end = cursor + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[cursor]:
            end += 1
        average_rank = (cursor + 1 + end) / 2
        ranks[order[cursor:end]] = average_rank
        cursor = end
    rank_sum = ranks[labels].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def svg_sequence_distribution(sequence: pd.DataFrame, path: Path) -> None:
    groups = []
    values_all = []
    for teacher_index, teacher_key in enumerate(TEACHERS):
        for correct in (True, False):
            values = sequence.loc[sequence["correct"] == correct, f"{teacher_key}_adv_mean"].to_numpy(float)
            name = f"{TEACHERS[teacher_key]} / {'correct' if correct else 'incorrect'}"
            groups.append((name, values))
            values_all.extend(values.tolist())
    lower, upper = np.quantile(np.asarray(values_all), [0.01, 0.99])
    if upper <= lower:
        upper = lower + 1.0
    edges = np.linspace(lower, upper, 31)
    line_series = []
    for name, values in groups:
        clipped = np.clip(values, lower, upper)
        hist, _ = np.histogram(clipped, bins=edges)
        density = hist / max(1, hist.sum()) * 100
        line_series.append((name, density.tolist()))

    original_labels = list(BIN_LABELS)
    try:
        BIN_LABELS[:] = [format_number((edges[i] + edges[i + 1]) / 2) for i in range(30)]
        svg_line_chart(
            line_series,
            path,
            title="Sequence-mean advantage distribution by correctness",
            ylabel="Share of sequences in group (%)",
        )
    finally:
        BIN_LABELS[:] = original_labels


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(args.input)
    probability = frame["student_prob"].astype(float).clip(0.0, 1.0)
    frame["probability_bin_index"] = np.minimum(9, np.maximum(0, (probability * 10).astype(int)))
    counts = frame.groupby("probability_bin_index").size().reindex(range(10), fill_value=0)
    token_share = (100 * counts / counts.sum()).to_list()

    rows = []
    teacher_metrics: dict[str, dict[str, list[float]]] = {}
    sequence_base = frame[["sequence_id", "correct", "response_length"]].drop_duplicates("sequence_id")
    sequence = sequence_base.copy()
    for teacher_key, teacher_label in TEACHERS.items():
        gap = frame[f"{teacher_key}_prob"].astype(float) - probability
        advantage = frame[f"{teacher_key}_logprob"].astype(float) - frame["student_logprob"].astype(float)
        frame[f"{teacher_key}_gap"] = gap
        frame[f"{teacher_key}_abs_gap"] = gap.abs()
        frame[f"{teacher_key}_relative_gap_log10"] = np.log10(1 + gap.abs() / probability.clip(lower=1e-12))
        frame[f"{teacher_key}_advantage"] = advantage
        frame[f"{teacher_key}_abs_advantage"] = advantage.abs()
        frame[f"{teacher_key}_vanilla_proxy"] = advantage.abs() * (1 - probability)
        frame[f"{teacher_key}_bernoulli_proxy"] = gap.abs()
        grouped = frame.groupby("probability_bin_index")
        metrics = {
            "signed_gap_mean": grouped[f"{teacher_key}_gap"].mean().reindex(range(10), fill_value=0).to_list(),
            "absolute_gap_mean": grouped[f"{teacher_key}_abs_gap"].mean().reindex(range(10), fill_value=0).to_list(),
            "relative_gap_log10_mean": grouped[f"{teacher_key}_relative_gap_log10"].mean().reindex(range(10), fill_value=0).to_list(),
            "signed_advantage_mean": grouped[f"{teacher_key}_advantage"].mean().reindex(range(10), fill_value=0).to_list(),
            "absolute_advantage_mean": grouped[f"{teacher_key}_abs_advantage"].mean().reindex(range(10), fill_value=0).to_list(),
            "vanilla_proxy_mean": grouped[f"{teacher_key}_vanilla_proxy"].mean().reindex(range(10), fill_value=0).to_list(),
        }
        vanilla_sums = grouped[f"{teacher_key}_vanilla_proxy"].sum().reindex(range(10), fill_value=0)
        bernoulli_sums = grouped[f"{teacher_key}_bernoulli_proxy"].sum().reindex(range(10), fill_value=0)
        metrics["vanilla_mass_percent"] = (100 * vanilla_sums / vanilla_sums.sum()).to_list()
        metrics["bernoulli_mass_percent"] = (100 * bernoulli_sums / bernoulli_sums.sum()).to_list()
        teacher_metrics[teacher_key] = metrics

        sequence_aggregated = frame.groupby("sequence_id")[f"{teacher_key}_advantage"].agg(["mean", "sum"])
        sequence = sequence.merge(
            sequence_aggregated.rename(
                columns={"mean": f"{teacher_key}_adv_mean", "sum": f"{teacher_key}_adv_sum"}
            ),
            on="sequence_id",
            validate="one_to_one",
        )
        for bin_index, bin_label in enumerate(BIN_LABELS):
            row = {
                "teacher": teacher_label,
                "probability_bin": bin_label,
                "count": int(counts.iloc[bin_index]),
                "token_share_percent": token_share[bin_index],
            }
            row.update({name: values[bin_index] for name, values in metrics.items()})
            rows.append(row)

    labels = sequence["correct"].astype(bool).to_numpy()
    discrimination = {}
    for teacher_key, teacher_label in TEACHERS.items():
        scores = sequence[f"{teacher_key}_adv_mean"].to_numpy(float)
        correct_mean = float(scores[labels].mean()) if labels.any() else None
        incorrect_mean = float(scores[~labels].mean()) if (~labels).any() else None
        discrimination[teacher_key] = {
            "teacher": teacher_label,
            "correct_sequence_count": int(labels.sum()),
            "incorrect_sequence_count": int((~labels).sum()),
            "correct_mean_advantage": correct_mean,
            "incorrect_mean_advantage": incorrect_mean,
            "correct_minus_incorrect": (
                correct_mean - incorrect_mean if correct_mean is not None and incorrect_mean is not None else None
            ),
            "correctness_auroc_from_mean_advantage": auc_score(scores, labels),
        }

    with (args.output_dir / "binned_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sequence.to_csv(args.output_dir / "per_sequence_statistics.csv", index=False)
    summary = {
        "input": str(args.input),
        "num_tokens": int(len(frame)),
        "num_sequences": int(len(sequence)),
        "correct_sequences": int(labels.sum()),
        "incorrect_sequences": int((~labels).sum()),
        "token_share_percent": token_share,
        "teachers": teacher_metrics,
        "correctness_discrimination": discrimination,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    teacher_series = lambda metric: [
        (label, teacher_metrics[key][metric]) for key, label in TEACHERS.items()
    ]
    svg_line_chart(
        [("Fixed Qwen3-1.7B rollout", token_share)],
        args.output_dir / "01_student_probability_distribution.svg",
        title="Student sampled-token probability distribution",
        ylabel="Share of sampled tokens (%)",
    )
    svg_line_chart(teacher_series("signed_gap_mean"), args.output_dir / "02_signed_probability_gap.svg", title="Signed teacher-student probability gap", ylabel="Mean [pT(y_t) - pS(y_t)]", signed=True)
    svg_line_chart(teacher_series("absolute_gap_mean"), args.output_dir / "03_absolute_probability_gap.svg", title="Absolute teacher-student probability gap", ylabel="Mean |pT(y_t) - pS(y_t)|")
    svg_line_chart(teacher_series("relative_gap_log10_mean"), args.output_dir / "04_relative_probability_gap.svg", title="Relative probability gap", ylabel="Mean log10(1 + |pT-pS| / max(pS, 1e-12))")
    svg_line_chart(teacher_series("signed_advantage_mean"), args.output_dir / "05a_signed_logratio_advantage.svg", title="Signed OPD log-ratio advantage", ylabel="Mean [log pT(y_t) - log pS(y_t)]", signed=True)
    svg_line_chart(teacher_series("absolute_advantage_mean"), args.output_dir / "05b_absolute_logratio_advantage.svg", title="Absolute OPD log-ratio disagreement", ylabel="Mean |log pT(y_t) - log pS(y_t)|")
    svg_line_chart(teacher_series("vanilla_proxy_mean"), args.output_dir / "06_vanilla_per_token_gradient_proxy.svg", title="Per-token Vanilla OPD gradient proxy", ylabel="Mean |log pT-log pS| (1-pS)")
    svg_line_chart(teacher_series("vanilla_mass_percent"), args.output_dir / "07_vanilla_gradient_mass.svg", title="Vanilla OPD gradient-proxy mass by probability", ylabel="Share of total Vanilla gradient mass (%)")
    svg_line_chart(teacher_series("bernoulli_mass_percent"), args.output_dir / "08_bernoulli_gradient_mass.svg", title="Bernoulli OPD gradient-proxy mass by probability", ylabel="Share of total Bernoulli gradient mass (%)")
    svg_sequence_distribution(sequence, args.output_dir / "09_sequence_mean_advantage_distribution.svg")

    correct_values = [discrimination[key]["correct_mean_advantage"] or 0.0 for key in TEACHERS]
    incorrect_values = [discrimination[key]["incorrect_mean_advantage"] or 0.0 for key in TEACHERS]
    annotations = [
        f"{TEACHERS[key]} AUROC={discrimination[key]['correctness_auroc_from_mean_advantage']:.4f}"
        if discrimination[key]["correctness_auroc_from_mean_advantage"] is not None
        else f"{TEACHERS[key]} AUROC=N/A"
        for key in TEACHERS
    ]
    # Shift signed means together for a nonnegative bar chart while preserving separation.
    offset = -min(0.0, *(correct_values + incorrect_values))
    svg_grouped_bars(
        list(TEACHERS.values()),
        [("Correct rollouts", [value + offset for value in correct_values]), ("Incorrect rollouts", [value + offset for value in incorrect_values])],
        args.output_dir / "10_correctness_discrimination.svg",
        title=f"Teacher advantage separation by rollout correctness (common display offset={offset:.4f})",
        ylabel="Mean sequence advantage + display offset",
        annotations=annotations,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
