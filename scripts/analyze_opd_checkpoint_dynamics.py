#!/usr/bin/env python3
"""Summarize on-policy student/teacher alignment across OPD checkpoints.

Each input is a fixed-probe *generated* dump: the checkpoint generated its own
trajectories and both that checkpoint and the teacher scored those exact token
IDs.  Optional top-k rows produced by OPD_FIXED_PROBE_TOPK enable distribution
overlap and coarse-entropy diagnostics without storing full-vocabulary logits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

from slime.utils.types import Sample


EPS = 1e-12
BIN_LABELS = [f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="STEP:LABEL:PATH",
        help="on-policy probe dump; repeat in desired plotting order",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def probability(logp: float) -> float:
    return min(1.0, max(0.0, math.exp(logp))) if math.isfinite(logp) else float("nan")


def scalar_reward(sample: Sample) -> float | None:
    reward = sample.reward
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            value = reward.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        numeric = [float(value) for value in reward.values() if isinstance(value, (int, float))]
        if len(numeric) == 1:
            return numeric[0]
    return None


def topk_metrics(student_row: Any, teacher_row: Any) -> tuple[float, float, float, float] | None:
    if not student_row or not teacher_row:
        return None
    student = {int(token): probability(float(logp)) for logp, token, *_ in student_row}
    teacher = {int(token): probability(float(logp)) for logp, token, *_ in teacher_row}
    union = set(student) | set(teacher)
    intersection = set(student) & set(teacher)
    jaccard = len(intersection) / max(1, len(union))
    overlap_mass = sum(min(student[token], teacher[token]) for token in intersection)

    def coarse_entropy(values: dict[int, float]) -> float:
        probs = list(values.values())
        tail = max(0.0, 1.0 - sum(probs))
        return -sum(value * math.log(max(value, EPS)) for value in probs + [tail] if value > 0)

    student_entropy = coarse_entropy(student)
    teacher_entropy = coarse_entropy(teacher)
    return jaccard, overlap_mass, student_entropy, teacher_entropy


def summarize(step: int, label: str, path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples = load_samples(path)
    counts = np.zeros(10, dtype=np.int64)
    abs_gap = np.zeros(10, dtype=np.float64)
    signed_gap = np.zeros(10, dtype=np.float64)
    vanilla_grad = np.zeros(10, dtype=np.float64)
    bernoulli_grad = np.zeros(10, dtype=np.float64)
    teacher_supported = np.zeros(10, dtype=np.float64)
    topk_sums = np.zeros(4, dtype=np.float64)
    topk_count = 0
    total_tokens = 0
    high05 = 0
    high09 = 0
    rewards: list[float] = []
    lengths: list[int] = []
    truncated = 0

    for sample in samples:
        scores = getattr(sample, "probe_scores", {}) or {}
        if label not in scores or "teacher" not in scores:
            raise ValueError(f"{path}: sample {sample.index} lacks {label!r} or teacher scores")
        student_score = scores[label]
        teacher_score = scores["teacher"]
        student_lp = student_score["chosen_log_probs"]
        teacher_lp = teacher_score["chosen_log_probs"]
        length = int(sample.response_length)
        if len(student_lp) != length or len(teacher_lp) != length:
            raise ValueError(f"{path}: score length mismatch for sample {sample.index}")
        response_tokens = [int(token) for token in sample.tokens[-length:]]
        eos_ids = {int(token) for token in student_score.get("eos_token_ids", [])}
        student_top = student_score.get("top_log_probs")
        teacher_top = teacher_score.get("top_log_probs")

        reward = scalar_reward(sample)
        if reward is not None:
            rewards.append(reward)
        lengths.append(length)
        if getattr(sample.status, "value", sample.status) == "truncated":
            truncated += 1

        for position, (slp, tlp, token_id) in enumerate(zip(student_lp, teacher_lp, response_tokens, strict=True)):
            if token_id in eos_ids or not (math.isfinite(float(slp)) and math.isfinite(float(tlp))):
                continue
            ps = probability(float(slp))
            pt = probability(float(tlp))
            index = min(9, max(0, int(ps * 10)))
            counts[index] += 1
            total_tokens += 1
            gap = pt - ps
            abs_gap[index] += abs(gap)
            signed_gap[index] += gap
            teacher_supported[index] += float(gap > 0)
            vanilla_grad[index] += abs(float(tlp) - float(slp)) * (1.0 - ps)
            bernoulli_grad[index] += abs(gap)
            high05 += int(ps > 0.5)
            high09 += int(ps > 0.9)
            if student_top is not None and teacher_top is not None:
                values = topk_metrics(student_top[position], teacher_top[position])
                if values is not None:
                    topk_sums += np.asarray(values)
                    topk_count += 1

    def weighted_mean(values: np.ndarray) -> float | None:
        return float(values.sum() / total_tokens) if total_tokens else None

    vanilla_total = float(vanilla_grad.sum())
    bernoulli_total = float(bernoulli_grad.sum())
    summary: dict[str, Any] = {
        "step": step,
        "label": label,
        "path": str(path),
        "samples": len(samples),
        "scored_tokens_non_eos": total_tokens,
        "accuracy_percent": 100.0 * float(np.mean(rewards)) if rewards else None,
        "mean_response_length": float(np.mean(lengths)) if lengths else None,
        "truncation_percent": 100.0 * truncated / len(samples) if samples else None,
        "pS_gt_0.5_percent": 100.0 * high05 / total_tokens if total_tokens else None,
        "pS_gt_0.9_percent": 100.0 * high09 / total_tokens if total_tokens else None,
        "mean_abs_probability_gap": weighted_mean(abs_gap),
        "mean_signed_probability_gap": weighted_mean(signed_gap),
        "teacher_supported_percent": 100.0 * float(teacher_supported.sum()) / total_tokens if total_tokens else None,
        "vanilla_gradient_mass_pS_gt_0.9_percent": 100.0 * float(vanilla_grad[9]) / vanilla_total if vanilla_total else None,
        "bernoulli_gradient_mass_pS_gt_0.9_percent": 100.0 * float(bernoulli_grad[9]) / bernoulli_total if bernoulli_total else None,
        "topk_jaccard_mean": float(topk_sums[0] / topk_count) if topk_count else None,
        "topk_probability_overlap_mean": float(topk_sums[1] / topk_count) if topk_count else None,
        "student_coarse_entropy_mean": float(topk_sums[2] / topk_count) if topk_count else None,
        "teacher_coarse_entropy_mean": float(topk_sums[3] / topk_count) if topk_count else None,
        "coarse_entropy_gap_student_minus_teacher": float((topk_sums[2] - topk_sums[3]) / topk_count) if topk_count else None,
    }
    bins = []
    for index, bin_label in enumerate(BIN_LABELS):
        count = int(counts[index])
        bins.append(
            {
                "step": step,
                "label": label,
                "probability_bin": bin_label,
                "count": count,
                "token_share_percent": 100.0 * count / total_tokens if total_tokens else 0.0,
                "mean_abs_probability_gap": float(abs_gap[index] / count) if count else None,
                "mean_signed_probability_gap": float(signed_gap[index] / count) if count else None,
                "teacher_supported_percent": 100.0 * float(teacher_supported[index]) / count if count else None,
                "vanilla_gradient_mass_percent": 100.0 * float(vanilla_grad[index]) / vanilla_total if vanilla_total else 0.0,
                "bernoulli_gradient_mass_percent": 100.0 * float(bernoulli_grad[index]) / bernoulli_total if bernoulli_total else 0.0,
            }
        )
    return summary, bins


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output_dir: Path, summaries: list[dict[str, Any]], bins: list[dict[str, Any]]) -> None:
    if plt is None:
        return
    steps = [row["step"] for row in summaries]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    panels = [
        ("accuracy_percent", "Accuracy (%)"),
        ("mean_response_length", "Mean response length"),
        ("pS_gt_0.9_percent", "Tokens with pS > 0.9 (%)"),
        ("mean_abs_probability_gap", "Mean |pT-pS|"),
        ("mean_signed_probability_gap", "Mean pT-pS"),
        ("teacher_supported_percent", "Teacher-supported tokens (%)"),
    ]
    for axis, (key, title) in zip(axes.flat, panels, strict=True):
        values = [row[key] for row in summaries]
        axis.plot(steps, values, marker="o")
        axis.set_title(title)
        axis.set_xlabel("Checkpoint step")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "checkpoint_dynamics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(steps, [row["vanilla_gradient_mass_pS_gt_0.9_percent"] for row in summaries], marker="o", label="Vanilla proxy")
    axes[0].plot(steps, [row["bernoulli_gradient_mass_pS_gt_0.9_percent"] for row in summaries], marker="o", label="Bernoulli proxy")
    axes[0].set_title("Gradient-proxy mass on pS > 0.9")
    axes[0].set_ylabel("Share of total mass (%)")
    axes[0].set_xlabel("Checkpoint step")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    for summary in summaries:
        rows = [row for row in bins if row["step"] == summary["step"]]
        axes[1].plot(BIN_LABELS, [row["token_share_percent"] for row in rows], marker="o", label=str(summary["step"]))
    axes[1].set_title("On-policy sampled-token pS distribution")
    axes[1].set_ylabel("Token share (%)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(title="step")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "high_probability_dynamics.png", dpi=180)
    plt.close(fig)

    if all(row["topk_jaccard_mean"] is not None for row in summaries):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for axis, key, title in (
            (axes[0], "topk_jaccard_mean", "Student/teacher top-k Jaccard"),
            (axes[1], "topk_probability_overlap_mean", "Top-k probability overlap"),
            (axes[2], "coarse_entropy_gap_student_minus_teacher", "Coarse entropy: student - teacher"),
        ):
            axis.plot(steps, [row[key] for row in summaries], marker="o")
            axis.set_title(title)
            axis.set_xlabel("Checkpoint step")
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "topk_alignment_dynamics.png", dpi=180)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    all_bins: list[dict[str, Any]] = []
    for spec in args.checkpoint:
        step_text, label, path_text = spec.split(":", 2)
        summary, bins = summarize(int(step_text), label, Path(path_text))
        summaries.append(summary)
        all_bins.extend(bins)
    summaries.sort(key=lambda row: row["step"])
    all_bins.sort(key=lambda row: (row["step"], row["probability_bin"]))
    (args.output_dir / "summary.json").write_text(
        json.dumps({"checkpoints": summaries, "bins": all_bins}, indent=2) + "\n"
    )
    write_csv(args.output_dir / "checkpoint_summary.csv", summaries)
    write_csv(args.output_dir / "probability_bins.csv", all_bins)
    plot(args.output_dir, summaries, all_bins)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
