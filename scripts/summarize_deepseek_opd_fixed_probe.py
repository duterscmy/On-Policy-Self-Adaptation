#!/usr/bin/env python3
"""Build Qwen-style OPD probability/advantage plots for the DeepSeek probe."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from slime.utils.types import Sample


BIN_EDGES = np.arange(-12.0, 0.5, 0.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-dir", type=Path, required=True)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    return [Sample.from_dict(item) if isinstance(item, dict) else item for item in samples]


def sample_key(sample: Sample) -> tuple[int, tuple[int, ...]]:
    return int(sample.index), tuple(int(value) for value in sample.tokens)


def merge_label(destination: list[Sample], source: list[Sample], label: str) -> None:
    source_by_key = {sample_key(sample): sample for sample in source}
    for sample in destination:
        peer = source_by_key.get(sample_key(sample))
        if peer is None:
            raise ValueError(f"Missing fixed trajectory for sample index {sample.index}")
        peer_scores = getattr(peer, "probe_scores", {}) or {}
        if label not in peer_scores:
            raise ValueError(f"Missing {label} scores for sample index {sample.index}")
        scores = dict(getattr(sample, "probe_scores", {}) or {})
        scores[label] = peer_scores[label]
        sample.probe_scores = scores


def token_frame(
    samples: list[Sample],
    student_label: str,
    comparator_label: str,
    pair_label: str,
) -> pd.DataFrame:
    columns: dict[str, list[Any]] = {
        "trajectory_source": [],
        "scorer": [],
        "sample_index": [],
        "response_position": [],
        "correct": [],
        "student_logprob": [],
        "teacher_logprob": [],
    }
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        student = scores[student_label]["chosen_log_probs"]
        comparator = scores[comparator_label]["chosen_log_probs"]
        if len(student) != len(comparator):
            raise ValueError(f"Score length mismatch for sample {sample.index}: {len(student)} vs {len(comparator)}")
        reward = sample.reward
        if isinstance(reward, dict):
            reward = next((reward.get(key) for key in ("score", "reward", "math", "accuracy") if isinstance(reward.get(key), (int, float))), 0)
        is_correct = float(reward or 0) > 0
        size = len(student)
        columns["trajectory_source"].extend(["base"] * size)
        columns["scorer"].extend([pair_label] * size)
        columns["sample_index"].extend([int(sample.index)] * size)
        columns["response_position"].extend(range(size))
        columns["correct"].extend([is_correct] * size)
        columns["student_logprob"].extend(float(value) for value in student)
        columns["teacher_logprob"].extend(float(value) for value in comparator)
    frame = pd.DataFrame(columns)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["student_logprob", "teacher_logprob"])
    frame["student_probability"] = np.exp(frame["student_logprob"])
    frame["teacher_probability"] = np.exp(frame["teacher_logprob"])
    frame["prob_diff_signed"] = frame["teacher_probability"] - frame["student_probability"]
    frame["prob_diff_abs"] = frame["prob_diff_signed"].abs()
    frame["logratio_signed"] = frame["teacher_logprob"] - frame["student_logprob"]
    frame["logratio_abs"] = frame["logratio_signed"].abs()
    frame["grad_proxy_abs"] = frame["logratio_abs"] * (1.0 - frame["student_probability"])
    return frame


def add_bins(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    clipped = output["student_logprob"].clip(lower=-12.0, upper=-1e-9)
    output["logp_bin"] = pd.cut(clipped, bins=BIN_EDGES, include_lowest=True)
    return output.dropna(subset=["logp_bin"])


def aggregate_bins(frame: pd.DataFrame) -> pd.DataFrame:
    binned = add_bins(frame)
    grouped = binned.groupby("logp_bin", observed=True)
    output = grouped.agg(
        count=("student_logprob", "size"),
        student_logprob_mean=("student_logprob", "mean"),
        student_logprob_median=("student_logprob", "median"),
        prob_diff_abs_mean=("prob_diff_abs", "mean"),
        prob_diff_abs_median=("prob_diff_abs", "median"),
        prob_diff_abs_q25=("prob_diff_abs", lambda values: values.quantile(0.25)),
        prob_diff_abs_q75=("prob_diff_abs", lambda values: values.quantile(0.75)),
        logratio_abs_mean=("logratio_abs", "mean"),
        logratio_abs_median=("logratio_abs", "median"),
        logratio_abs_q25=("logratio_abs", lambda values: values.quantile(0.25)),
        logratio_abs_q75=("logratio_abs", lambda values: values.quantile(0.75)),
        grad_proxy_abs_mean=("grad_proxy_abs", "mean"),
        grad_proxy_abs_median=("grad_proxy_abs", "median"),
        grad_proxy_abs_q25=("grad_proxy_abs", lambda values: values.quantile(0.25)),
        grad_proxy_abs_q75=("grad_proxy_abs", lambda values: values.quantile(0.75)),
        grad_proxy_abs_sum=("grad_proxy_abs", "sum"),
    ).reset_index()
    output["token_share"] = output["count"] / output["count"].sum()
    gradient_total = output["grad_proxy_abs_sum"].sum()
    output["grad_mass_share"] = output["grad_proxy_abs_sum"] / gradient_total if gradient_total else 0.0
    output["bin_label"] = output["logp_bin"].astype(str)
    return output


def set_ticks(axis: Any, labels: list[str], max_ticks: int = 12) -> None:
    count = len(labels)
    indices = np.arange(count) if count <= max_ticks else np.unique(np.linspace(0, count - 1, max_ticks).round().astype(int))
    axis.set_xticks(indices)
    axis.set_xticklabels([labels[index] for index in indices], rotation=45, ha="right")


def save_figure(figure: Any, output_base: Path) -> None:
    figure.tight_layout()
    figure.savefig(output_base.with_suffix(".pdf"), dpi=200, bbox_inches="tight")
    figure.savefig(output_base.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)


def write_qwen_style_plots(frame: pd.DataFrame, output_dir: Path, title_suffix: str) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = aggregate_bins(frame)
    stats.to_csv(output_dir / "binned_statistics.csv", index=False)
    x = np.arange(len(stats))
    labels = stats["bin_label"].tolist()

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(x, 100 * stats["token_share"])
    axis.set_xlabel("Student sampled-token log-probability bin")
    axis.set_ylabel("Share of sampled tokens (%)")
    axis.set_title(f"Student sampled-token log-probability distribution — {title_suffix}")
    set_ticks(axis, labels)
    save_figure(figure, output_dir / "01_student_logprob_distribution")

    for filename, metric, q25, q75, ylabel, title in (
        ("02_absolute_probability_gap", "prob_diff_abs_median", "prob_diff_abs_q25", "prob_diff_abs_q75", "Median |p_teacher - p_student|", "Absolute teacher-student probability disagreement"),
        ("03_logratio_gap", "logratio_abs_median", "logratio_abs_q25", "logratio_abs_q75", "Median |log p_teacher - log p_student|", "Reverse-KL log-ratio disagreement"),
    ):
        figure, axis = plt.subplots(figsize=(10, 5))
        share_axis = axis.twinx()
        axis.bar(x, stats[metric], alpha=0.75)
        axis.fill_between(x, stats[q25], stats[q75], alpha=0.15)
        share_axis.plot(x, 100 * stats["token_share"], marker="o", linewidth=1.5)
        axis.set_xlabel("Student sampled-token log-probability bin")
        axis.set_ylabel(ylabel)
        share_axis.set_ylabel("Share of sampled tokens (%)")
        axis.set_title(f"{title} — {title_suffix}")
        set_ticks(axis, labels)
        save_figure(figure, output_dir / filename)

    figure, axis = plt.subplots(figsize=(10, 5))
    mass_axis = axis.twinx()
    axis.bar(x, stats["grad_proxy_abs_median"], alpha=0.75)
    mass_axis.plot(x, 100 * stats["grad_mass_share"], marker="o", linewidth=1.5)
    axis.set_xlabel("Student sampled-token log-probability bin")
    axis.set_ylabel("Median per-token |A|(1-p_s)")
    mass_axis.set_ylabel("Share of total gradient-proxy mass (%)")
    axis.set_title(f"Per-token gradient intensity vs total training-signal mass — {title_suffix}")
    set_ticks(axis, labels)
    save_figure(figure, output_dir / "04_gradient_signal")
    return stats


def scalar_summary(frame: pd.DataFrame) -> dict[str, Any]:
    gradient_total = float(frame["grad_proxy_abs"].sum())
    high = frame["student_probability"] > 0.5
    summary: dict[str, Any] = {
        "num_tokens": int(len(frame)),
        "num_samples": int(frame["sample_index"].nunique()),
        "student_probability_mean": float(frame["student_probability"].mean()),
        "student_probability_median": float(frame["student_probability"].median()),
        "teacher_probability_mean": float(frame["teacher_probability"].mean()),
        "teacher_probability_median": float(frame["teacher_probability"].median()),
        "advantage_signed_mean": float(frame["logratio_signed"].mean()),
        "advantage_signed_median": float(frame["logratio_signed"].median()),
        "advantage_abs_mean": float(frame["logratio_abs"].mean()),
        "advantage_abs_median": float(frame["logratio_abs"].median()),
        "advantage_abs_p90": float(frame["logratio_abs"].quantile(0.90)),
        "probability_gap_abs_mean": float(frame["prob_diff_abs"].mean()),
        "probability_gap_abs_median": float(frame["prob_diff_abs"].median()),
        "gradient_proxy_abs_mean": float(frame["grad_proxy_abs"].mean()),
        "gradient_proxy_abs_median": float(frame["grad_proxy_abs"].median()),
        "teacher_higher_probability_fraction": float((frame["logratio_signed"] > 0).mean()),
        "student_higher_probability_fraction": float((frame["logratio_signed"] < 0).mean()),
        "high_confidence_token_fraction": float(high.mean()),
        "high_confidence_gradient_mass_fraction": float(frame.loc[high, "grad_proxy_abs"].sum() / gradient_total) if gradient_total else 0.0,
    }
    for threshold in (0.1, 0.25, 0.5, 1.0):
        summary[f"advantage_abs_le_{threshold:g}_fraction"] = float((frame["logratio_abs"] <= threshold).mean())
    return summary


def training_direction_summary(samples: list[Sample]) -> dict[str, Any]:
    base_values: list[float] = []
    teacher_values: list[float] = []
    step99_values: list[float] = []
    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        base_values.extend(float(value) for value in scores["base"]["chosen_log_probs"])
        teacher_values.extend(float(value) for value in scores["teacher"]["chosen_log_probs"])
        step99_values.extend(float(value) for value in scores["step99"]["chosen_log_probs"])
    base = np.asarray(base_values)
    teacher = np.asarray(teacher_values)
    step99 = np.asarray(step99_values)
    teacher_direction = teacher - base
    training_change = step99 - base
    initial_gap = np.abs(teacher_direction)
    final_gap = np.abs(teacher - step99)
    denominator = float(np.linalg.norm(teacher_direction) * np.linalg.norm(training_change))
    nonzero = (teacher_direction != 0) & (training_change != 0)
    return {
        "num_tokens": int(base.size),
        "direction_agreement_fraction": float((np.sign(teacher_direction[nonzero]) == np.sign(training_change[nonzero])).mean()),
        "direction_cosine": float(np.dot(teacher_direction, training_change) / denominator) if denominator else None,
        "initial_teacher_gap_abs_mean": float(initial_gap.mean()),
        "step99_teacher_gap_abs_mean": float(final_gap.mean()),
        "initial_teacher_gap_abs_median": float(np.median(initial_gap)),
        "step99_teacher_gap_abs_median": float(np.median(final_gap)),
        "gap_shrunk_token_fraction": float((final_gap < initial_gap).mean()),
        "mean_gap_relative_change": float((final_gap.mean() - initial_gap.mean()) / initial_gap.mean()),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# DeepSeek-R1-Distill Vanilla OPD probability/advantage probe",
        "",
        "All rows use the exact same trajectories generated by the untrained student0. The two comparisons are student0 vs the 7B teacher and student0 vs checkpoint step99.",
        "",
    ]
    lines.extend([
        "## Same student0 trajectories",
        "",
        "| comparison | tokens | median p0 | median pOther | median |gap| | mean |gap| | median absolute probability gap | |gap|≤0.25 | high-p token share | high-p signal mass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, item in summary["pairs"].items():
        lines.append("| " + " | ".join([
            label,
            fmt(item["num_tokens"]),
            fmt(item["student_probability_median"]),
            fmt(item["teacher_probability_median"]),
            fmt(item["advantage_abs_median"]),
            fmt(item["advantage_abs_mean"]),
            fmt(item["probability_gap_abs_median"]),
            fmt(item["advantage_abs_le_0.25_fraction"]),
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
    ])
    lines.extend([
        "The four Qwen-style figures are saved under `student0_vs_teacher/` and `student0_vs_step99/` in both PNG and PDF formats.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    probe_dir = args.probe_dir
    fixed = load_samples(probe_dir / "generated_base" / "rollout_data" / "eval_0.pt")
    merge_label(fixed, load_samples(probe_dir / "cross_base_scored_by_step99.pt"), "step99")

    output_dir = probe_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"pairs": {}}
    all_frames: list[pd.DataFrame] = []
    for comparator, pair_label in (("teacher", "student0_vs_teacher"), ("step99", "student0_vs_step99")):
        frame = token_frame(fixed, "base", comparator, pair_label)
        summary["pairs"][pair_label] = scalar_summary(frame)
        write_qwen_style_plots(frame, output_dir / pair_label, pair_label.replace("_", " "))
        all_frames.append(frame)
    summary["training_direction"] = training_direction_summary(fixed)

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_parquet(output_dir / "token_level_all.parquet", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report = markdown_report(summary)
    (output_dir / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
