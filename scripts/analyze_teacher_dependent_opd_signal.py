#!/usr/bin/env python3
"""Diagnose why Bernoulli OPD depends on the choice of teacher.

Both teachers must have scored the same fixed student trajectories.  The
analysis separates raw gradient scale from signal allocation and asks whether
each objective's sequence-level signal distinguishes correct from incorrect
student rollouts, including within-problem comparisons.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


BIN_LABELS = [f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)]
TEACHERS = {
    "teacher4b": "Qwen3-4B-Instruct-2507",
    "teacher8b_rl": "Qwen3-8B-DAPO (RL)",
}
METHODS = {
    "vanilla": "Vanilla OPD",
    "bernoulli": "Bernoulli OPD",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dump", type=Path, required=True)
    parser.add_argument("--teacher-4b-scores", type=Path, required=True)
    parser.add_argument("--teacher-8b-rl-scores", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--student-scores",
        type=Path,
        default=None,
        help=(
            "Optional fixed-token rescoring of the student (T=1, untruncated softmax). "
            "When omitted, the sampler-reported rollout_log_probs are used, which include "
            "the rollout temperature and top-p/top-k renormalization."
        ),
    )
    parser.add_argument("--student-scores-label", default="student_t1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def sample_key(sample: Sample) -> tuple[int | None, tuple[int, ...]]:
    return sample.index, tuple(int(token) for token in sample.tokens)


def score_lookup(path: Path, label: str) -> dict[tuple[int | None, tuple[int, ...]], list[float]]:
    output = {}
    for sample in load_samples(path):
        scores = getattr(sample, "probe_scores", {}) or {}
        if label not in scores:
            raise ValueError(f"{path}: sample {sample.index} has no {label!r} score")
        output[sample_key(sample)] = [float(value) for value in scores[label]["chosen_log_probs"]]
    return output


def reward_value(sample: Sample) -> float | None:
    value = sample.reward
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            if isinstance(value.get(key), (int, float)):
                return float(value[key])
    return None


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    finite = np.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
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
        ranks[order[cursor:end]] = (cursor + 1 + end) / 2
        cursor = end
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def standardized_margin(scores: np.ndarray, labels: np.ndarray) -> float | None:
    correct = np.asarray(scores, dtype=float)[labels]
    incorrect = np.asarray(scores, dtype=float)[~labels]
    if len(correct) < 2 or len(incorrect) < 2:
        return None
    pooled_variance = (
        (len(correct) - 1) * correct.var(ddof=1) + (len(incorrect) - 1) * incorrect.var(ddof=1)
    ) / (len(correct) + len(incorrect) - 2)
    if pooled_variance <= 0:
        return None
    return float((correct.mean() - incorrect.mean()) / math.sqrt(pooled_variance))


def within_problem_margin(frame: pd.DataFrame, score_column: str) -> tuple[float | None, float | None, int]:
    differences: list[float] = []
    pair_wins: list[float] = []
    for _, group in frame.groupby("problem_id", sort=False):
        correct = group.loc[group["correct"], score_column].to_numpy(float)
        incorrect = group.loc[~group["correct"], score_column].to_numpy(float)
        if len(correct) == 0 or len(incorrect) == 0:
            continue
        differences.append(float(correct.mean() - incorrect.mean()))
        comparisons = correct[:, None] - incorrect[None, :]
        pair_wins.extend((comparisons > 0).astype(float).ravel())
        pair_wins.extend((0.5 * (comparisons == 0)).astype(float).ravel())
    if not differences:
        return None, None, 0
    # pair_wins contains a zero contribution for losses and 0.5 for ties.
    total_pairs = 0
    win_total = 0.0
    for _, group in frame.groupby("problem_id", sort=False):
        correct = group.loc[group["correct"], score_column].to_numpy(float)
        incorrect = group.loc[~group["correct"], score_column].to_numpy(float)
        if len(correct) == 0 or len(incorrect) == 0:
            continue
        comparisons = correct[:, None] - incorrect[None, :]
        win_total += float((comparisons > 0).sum() + 0.5 * (comparisons == 0).sum())
        total_pairs += int(comparisons.size)
    return float(np.mean(differences)), win_total / total_pairs, len(differences)


def bootstrap_ci(
    frame: pd.DataFrame,
    score_column: str,
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    replicates: int,
    seed: int,
) -> tuple[float | None, float | None]:
    problem_ids = frame["problem_id"].drop_duplicates().to_numpy()
    groups = {key: value for key, value in frame.groupby("problem_id", sort=False)}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(replicates):
        selected = rng.choice(problem_ids, size=len(problem_ids), replace=True)
        scores = np.concatenate([groups[key][score_column].to_numpy(float) for key in selected])
        labels = np.concatenate([groups[key]["correct"].to_numpy(bool) for key in selected])
        value = metric(scores, labels)
        if value is not None and math.isfinite(value):
            estimates.append(float(value))
    if not estimates:
        return None, None
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def build_token_frame(
    source: list[Sample],
    teacher_scores: dict[str, dict[tuple[int | None, tuple[int, ...]], list[float]]],
    special_ids: set[int],
    student_scores: dict[tuple[int | None, tuple[int, ...]], list[float]] | None = None,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for sequence_number, sample in enumerate(source):
        length = int(sample.response_length)
        sampler_logprob = sample.rollout_log_probs
        if sampler_logprob is None or len(sampler_logprob) != length:
            raise ValueError(f"Sample {sample.index}: missing/aligned rollout_log_probs")
        if student_scores is None:
            student_logprob = sampler_logprob
        else:
            student_logprob = student_scores.get(sample_key(sample))
            if student_logprob is None or len(student_logprob) != length:
                raise ValueError(f"Sample {sample.index}: missing/aligned student rescoring")
        response_tokens = np.asarray(sample.tokens[-length:], dtype=np.int64)
        keep = np.asarray([int(token) not in special_ids for token in response_tokens], dtype=bool)
        if sample.loss_mask is not None:
            if len(sample.loss_mask) != length:
                raise ValueError(f"Sample {sample.index}: loss_mask length mismatch")
            keep &= np.asarray(sample.loss_mask, dtype=bool)
        key = sample_key(sample)
        columns: dict[str, Any] = {
            "sequence_id": np.repeat(sequence_number, int(keep.sum())),
            "sample_index": np.repeat(sample.index, int(keep.sum())),
            "problem_id": np.repeat(
                sample.group_index
                if sample.group_index is not None
                else (sample.metadata or {}).get("source_index", sample.index),
                int(keep.sum()),
            ),
            "correct": np.repeat((reward_value(sample) or 0.0) > 0.0, int(keep.sum())),
            "truncated": np.repeat(
                getattr(sample.status, "value", sample.status) == "truncated", int(keep.sum())
            ),
            "response_length": np.repeat(length, int(keep.sum())),
            "token_position": np.arange(length, dtype=np.int64)[keep],
            "relative_position": ((np.arange(length, dtype=float) + 0.5) / max(length, 1))[keep],
            "token_id": response_tokens[keep],
            "student_logprob": np.asarray(student_logprob, dtype=float)[keep],
            "sampler_logprob": np.asarray(sampler_logprob, dtype=float)[keep],
        }
        for teacher_key, lookup in teacher_scores.items():
            values = lookup.get(key)
            if values is None or len(values) != length:
                raise ValueError(f"Sample {sample.index}: missing/aligned {teacher_key} scores")
            columns[f"{teacher_key}_logprob"] = np.asarray(values, dtype=float)[keep]
        pieces.append(pd.DataFrame(columns))
    frame = pd.concat(pieces, ignore_index=True)
    frame["student_prob"] = np.exp(frame["student_logprob"].clip(lower=-80.0, upper=0.0))
    frame["probability_bin_index"] = np.minimum(9, (frame["student_prob"] * 10).astype(int))
    frame["position_bin_index"] = np.minimum(9, (frame["relative_position"] * 10).astype(int))
    return frame


def add_teacher_signals(frame: pd.DataFrame, teacher_key: str) -> dict[str, float]:
    p_s = frame["student_prob"].to_numpy(float)
    logp_s = frame["student_logprob"].to_numpy(float)
    logp_t = frame[f"{teacher_key}_logprob"].to_numpy(float)
    p_t = np.exp(np.clip(logp_t, -80.0, 0.0))
    gap = p_t - p_s
    advantage = logp_t - logp_s
    vanilla = advantage * (1.0 - p_s)
    bernoulli = gap
    frame[f"{teacher_key}_prob"] = p_t
    frame[f"{teacher_key}_gap"] = gap
    frame[f"{teacher_key}_abs_gap"] = np.abs(gap)
    frame[f"{teacher_key}_advantage"] = advantage
    frame[f"{teacher_key}_abs_advantage"] = np.abs(advantage)
    frame[f"{teacher_key}_vanilla_signal"] = vanilla
    frame[f"{teacher_key}_bernoulli_signal"] = bernoulli
    vanilla_scale = float(np.mean(np.abs(vanilla)))
    bernoulli_scale = float(np.mean(np.abs(bernoulli)))
    frame[f"{teacher_key}_vanilla_signal_matched"] = vanilla / max(vanilla_scale, 1e-12)
    frame[f"{teacher_key}_bernoulli_signal_matched"] = bernoulli / max(bernoulli_scale, 1e-12)
    return {
        "mean_abs_vanilla_signal": vanilla_scale,
        "mean_abs_bernoulli_signal": bernoulli_scale,
        "bernoulli_to_vanilla_raw_scale_ratio": bernoulli_scale / max(vanilla_scale, 1e-12),
    }


def binned_statistics(frame: pd.DataFrame, teacher_key: str, bin_column: str, labels: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(frame)
    vanilla_total = frame[f"{teacher_key}_vanilla_signal"].abs().sum()
    bernoulli_total = frame[f"{teacher_key}_bernoulli_signal"].abs().sum()
    for index, label in enumerate(labels):
        current = frame.loc[frame[bin_column] == index]
        row: dict[str, Any] = {
            "teacher_key": teacher_key,
            "teacher": TEACHERS[teacher_key],
            "bin": label,
            "count": len(current),
            "token_share_percent": 100.0 * len(current) / total,
            "signed_probability_gap_mean": current[f"{teacher_key}_gap"].mean(),
            "absolute_probability_gap_mean": current[f"{teacher_key}_abs_gap"].mean(),
            "absolute_logratio_mean": current[f"{teacher_key}_abs_advantage"].mean(),
            "vanilla_abs_signal_mean": current[f"{teacher_key}_vanilla_signal"].abs().mean(),
            "bernoulli_abs_signal_mean": current[f"{teacher_key}_bernoulli_signal"].abs().mean(),
            "vanilla_mass_percent": 100.0
            * current[f"{teacher_key}_vanilla_signal"].abs().sum()
            / max(vanilla_total, 1e-12),
            "bernoulli_mass_percent": 100.0
            * current[f"{teacher_key}_bernoulli_signal"].abs().sum()
            / max(bernoulli_total, 1e-12),
        }
        row["bernoulli_minus_vanilla_mass_pp"] = (
            row["bernoulli_mass_percent"] - row["vanilla_mass_percent"]
        )
        rows.append(row)
    return rows


def sequence_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    identity = ["sequence_id", "sample_index", "problem_id", "correct", "truncated", "response_length"]
    sequence = frame[identity].drop_duplicates("sequence_id").set_index("sequence_id")
    for teacher_key in TEACHERS:
        columns = [
            f"{teacher_key}_logprob",
            f"{teacher_key}_advantage",
            f"{teacher_key}_vanilla_signal_matched",
            f"{teacher_key}_bernoulli_signal_matched",
        ]
        means = frame.groupby("sequence_id")[columns].mean()
        means = means.rename(columns={column: f"{column}_mean" for column in columns})
        sequence = sequence.join(means)
        high = frame.loc[frame["student_prob"] >= 0.9]
        for method in METHODS:
            signal = f"{teacher_key}_{method}_signal_matched"
            high_summary = high.groupby("sequence_id")[signal].agg(
                **{
                    f"{signal}_highconf_mean": "mean",
                    f"{signal}_highconf_abs_mean": lambda value: value.abs().mean(),
                    f"{signal}_highconf_suppression_mean": lambda value: (-value).clip(lower=0).mean(),
                }
            )
            sequence = sequence.join(high_summary)
    return sequence.reset_index()


def discrimination_statistics(sequence: pd.DataFrame, replicates: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = sequence["correct"].to_numpy(bool)
    for teacher_index, teacher_key in enumerate(TEACHERS):
        score_columns = {
            "teacher_log_probability": f"{teacher_key}_logprob_mean",
            "logratio_advantage": f"{teacher_key}_advantage_mean",
            "vanilla": f"{teacher_key}_vanilla_signal_matched_mean",
            "bernoulli": f"{teacher_key}_bernoulli_signal_matched_mean",
        }
        for metric_index, (signal_name, column) in enumerate(score_columns.items()):
            scores = sequence[column].to_numpy(float)
            correct = scores[labels]
            incorrect = scores[~labels]
            auc = auc_score(scores, labels)
            margin = float(correct.mean() - incorrect.mean())
            within_margin, within_auc, mixed = within_problem_margin(sequence, column)
            auc_low, auc_high = bootstrap_ci(
                sequence,
                column,
                auc_score,
                replicates,
                101 + 10 * teacher_index + metric_index,
            )
            margin_low, margin_high = bootstrap_ci(
                sequence,
                column,
                lambda values, outcomes: float(values[outcomes].mean() - values[~outcomes].mean())
                if outcomes.any() and (~outcomes).any()
                else None,
                replicates,
                401 + 10 * teacher_index + metric_index,
            )
            rows.append(
                {
                    "teacher_key": teacher_key,
                    "teacher": TEACHERS[teacher_key],
                    "signal": signal_name,
                    "correct_sequences": int(labels.sum()),
                    "incorrect_sequences": int((~labels).sum()),
                    "correct_mean": float(correct.mean()),
                    "incorrect_mean": float(incorrect.mean()),
                    "correct_minus_incorrect": margin,
                    "standardized_margin": standardized_margin(scores, labels),
                    "auroc": auc,
                    "auroc_ci_low": auc_low,
                    "auroc_ci_high": auc_high,
                    "margin_ci_low": margin_low,
                    "margin_ci_high": margin_high,
                    "within_problem_correct_minus_incorrect": within_margin,
                    "within_problem_pairwise_auroc": within_auc,
                    "mixed_outcome_problems": mixed,
                }
            )
    return rows


def high_confidence_statistics(sequence: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for teacher_key in TEACHERS:
        for method in METHODS:
            prefix = f"{teacher_key}_{method}_signal_matched"
            for metric in ("mean", "abs_mean", "suppression_mean"):
                column = f"{prefix}_highconf_{metric}"
                correct = sequence.loc[sequence["correct"], column].dropna().to_numpy(float)
                incorrect = sequence.loc[~sequence["correct"], column].dropna().to_numpy(float)
                rows.append(
                    {
                        "teacher_key": teacher_key,
                        "teacher": TEACHERS[teacher_key],
                        "method": method,
                        "metric": metric,
                        "correct_mean": float(correct.mean()) if len(correct) else None,
                        "incorrect_mean": float(incorrect.mean()) if len(incorrect) else None,
                        "incorrect_minus_correct": (
                            float(incorrect.mean() - correct.mean())
                            if len(correct) and len(incorrect)
                            else None
                        ),
                    }
                )
    return rows


def create_plots(
    probability_bins: pd.DataFrame,
    discrimination: pd.DataFrame,
    output_dir: Path,
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return []
    colors = {"vanilla": "#4C78A8", "bernoulli": "#E45756"}
    teacher_colors = {"teacher4b": "#2A9D8F", "teacher8b_rl": "#E76F51"}
    x = np.arange(10)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for teacher_key, label in TEACHERS.items():
        current = probability_bins.loc[probability_bins["teacher_key"] == teacher_key]
        axes[0, 0].plot(
            x,
            current["absolute_probability_gap_mean"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=teacher_colors[teacher_key],
        )
        axes[0, 1].plot(
            x,
            current["signed_probability_gap_mean"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=teacher_colors[teacher_key],
        )
    width = 0.34
    for teacher_position, (teacher_key, teacher_label) in enumerate(TEACHERS.items()):
        current = probability_bins.loc[
            (probability_bins["teacher_key"] == teacher_key) & (probability_bins["bin"] == "0.9-1.0")
        ].iloc[0]
        axes[1, 0].bar(
            teacher_position - width / 2,
            current["vanilla_mass_percent"],
            width,
            color=colors["vanilla"],
            label="Vanilla" if teacher_position == 0 else None,
        )
        axes[1, 0].bar(
            teacher_position + width / 2,
            current["bernoulli_mass_percent"],
            width,
            color=colors["bernoulli"],
            label="Bernoulli" if teacher_position == 0 else None,
        )
    outcome = discrimination.loc[discrimination["signal"].isin(["vanilla", "bernoulli"])]
    for teacher_position, (teacher_key, teacher_label) in enumerate(TEACHERS.items()):
        current = outcome.loc[outcome["teacher_key"] == teacher_key].set_index("signal")
        for method_position, method in enumerate(METHODS):
            offset = (-0.5 if method_position == 0 else 0.5) * width
            axes[1, 1].bar(
                teacher_position + offset,
                current.loc[method, "auroc"],
                width,
                color=colors[method],
                label=METHODS[method] if teacher_position == 0 else None,
            )
    for axis in axes[0]:
        axis.set_xticks(x, BIN_LABELS, rotation=40, ha="right")
        axis.set_xlabel("Student sampled-token probability")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    axes[0, 0].set_title("Teacher–student absolute probability gap")
    axes[0, 0].set_ylabel("Mean |pT − pS|")
    axes[0, 1].set_title("Signed teacher correction")
    axes[0, 1].set_ylabel("Mean (pT − pS)")
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    teacher_short = ["4B-2507", "8B-RL"]
    axes[1, 0].set_xticks(range(2), teacher_short)
    axes[1, 0].set_title("Gradient mass assigned to pS ≥ 0.9")
    axes[1, 0].set_ylabel("Share of total absolute signal (%)")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].legend(frameon=False)
    axes[1, 1].set_xticks(range(2), teacher_short)
    axes[1, 1].set_title("Does the signal rank correct rollouts higher?")
    axes[1, 1].set_ylabel("Sequence-level correctness AUROC")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    axes[1, 1].grid(axis="y", alpha=0.25)
    axes[1, 1].legend(frameon=False)
    fig.tight_layout()
    paths = []
    for suffix in ("png", "pdf"):
        path = output_dir / f"teacher_dependent_signal_summary.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None, bbox_inches="tight")
        paths.append(str(path))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    for row, teacher_key in enumerate(TEACHERS):
        current = probability_bins.loc[probability_bins["teacher_key"] == teacher_key]
        axes[row, 0].plot(x, current["token_share_percent"], color="#777777", marker="o", label="Token share")
        axes[row, 0].plot(x, current["vanilla_mass_percent"], color=colors["vanilla"], marker="o", label="Vanilla mass")
        axes[row, 0].plot(x, current["bernoulli_mass_percent"], color=colors["bernoulli"], marker="o", label="Bernoulli mass")
        axes[row, 1].plot(x, current["vanilla_abs_signal_mean"], color=colors["vanilla"], marker="o", label="Vanilla")
        axes[row, 1].plot(x, current["bernoulli_abs_signal_mean"], color=colors["bernoulli"], marker="o", label="Bernoulli")
        axes[row, 0].set_ylabel(f"{TEACHERS[teacher_key]}\nshare (%)")
        axes[row, 1].set_ylabel(f"{TEACHERS[teacher_key]}\nmean |signal|")
    axes[0, 0].set_title("Token and total gradient-mass allocation")
    axes[0, 1].set_title("Per-token gradient proxy")
    for axis in axes.flat:
        axis.set_xticks(x, BIN_LABELS, rotation=40, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = output_dir / f"teacher_probability_bin_comparison.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None, bbox_inches="tight")
        paths.append(str(path))
    plt.close(fig)
    return paths


def markdown_report(summary: dict[str, Any], discrimination: pd.DataFrame) -> str:
    lines = [
        "# Teacher-dependent OPD signal analysis",
        "",
        "The two teachers score the exact same fixed Qwen3-1.7B AIME24 responses. No response is regenerated.",
        "Raw signal scale and globally mean-absolute-gradient-matched comparisons are reported separately.",
        "",
        "## Fixed rollout set",
        "",
        f"- Responses: {summary['num_sequences']} ({summary['correct_sequences']} correct, {summary['incorrect_sequences']} incorrect)",
        f"- Valid response tokens: {summary['num_tokens']:,}",
        f"- Truncated responses: {summary['truncated_sequences']}",
        "",
        "## Teacher/objective correctness discrimination",
        "",
        "| teacher | signal | AUROC | 95% CI | standardized correct−incorrect margin | within-problem AUROC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in discrimination.iterrows():
        lines.append(
            f"| {row['teacher']} | {row['signal']} | {row['auroc']:.3f} | "
            f"[{row['auroc_ci_low']:.3f}, {row['auroc_ci_high']:.3f}] | "
            f"{row['standardized_margin']:.3f} | {row['within_problem_pairwise_auroc']:.3f} |"
        )
    lines += ["", "## Scale and allocation", ""]
    for teacher_key, teacher in TEACHERS.items():
        item = summary["teachers"][teacher_key]
        lines += [
            f"### {teacher}",
            "",
            f"- Mean |Vanilla signal|: {item['mean_abs_vanilla_signal']:.6f}",
            f"- Mean |Bernoulli signal|: {item['mean_abs_bernoulli_signal']:.6f}",
            f"- Raw Bernoulli/Vanilla scale ratio: {item['bernoulli_to_vanilla_raw_scale_ratio']:.3f}",
            f"- Vanilla mass on pS≥0.9: {item['vanilla_high_conf_mass_percent']:.2f}%",
            f"- Bernoulli mass on pS≥0.9: {item['bernoulli_high_conf_mass_percent']:.2f}%",
            f"- Bernoulli−Vanilla correctness AUROC: {item['bernoulli_minus_vanilla_auroc']:+.3f}",
            f"- Bernoulli−Vanilla standardized margin: {item['bernoulli_minus_vanilla_standardized_margin']:+.3f}",
            "",
        ]
    lines += [
        "## Interpretation rule",
        "",
        "A larger Bernoulli high-confidence mass alone only proves redistribution. Evidence for a useful teacher-dependent redistribution requires Bernoulli to improve correctness AUROC/margin (preferably also within the same problem) for one teacher but not the other. Confidence intervals that overlap heavily should be treated as exploratory rather than causal proof.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = load_samples(args.source_dump)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    special_ids = {int(token) for token in tokenizer.all_special_ids}
    teacher_scores = {
        "teacher4b": score_lookup(args.teacher_4b_scores, "teacher4b"),
        "teacher8b_rl": score_lookup(args.teacher_8b_rl_scores, "teacher8b_rl"),
    }
    student_scores = (
        score_lookup(args.student_scores, args.student_scores_label) if args.student_scores else None
    )
    frame = build_token_frame(source, teacher_scores, special_ids, student_scores)
    scale_summary = {teacher_key: add_teacher_signals(frame, teacher_key) for teacher_key in TEACHERS}

    probability_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    for teacher_key in TEACHERS:
        probability_rows += binned_statistics(frame, teacher_key, "probability_bin_index", BIN_LABELS)
        position_rows += binned_statistics(
            frame,
            teacher_key,
            "position_bin_index",
            [f"{10 * index}-{10 * (index + 1)}%" for index in range(10)],
        )
    probability = pd.DataFrame(probability_rows)
    position = pd.DataFrame(position_rows)
    sequence = sequence_statistics(frame)
    discrimination = pd.DataFrame(discrimination_statistics(sequence, args.bootstrap_replicates))
    high_confidence = pd.DataFrame(high_confidence_statistics(sequence))

    frame.to_parquet(args.output_dir / "token_level_teacher_signals.parquet", index=False)
    probability.to_csv(args.output_dir / "probability_bin_statistics.csv", index=False)
    position.to_csv(args.output_dir / "position_bin_statistics.csv", index=False)
    sequence.to_csv(args.output_dir / "sequence_statistics.csv", index=False)
    discrimination.to_csv(args.output_dir / "outcome_discrimination.csv", index=False)
    high_confidence.to_csv(args.output_dir / "high_confidence_outcome_statistics.csv", index=False)

    summary: dict[str, Any] = {
        "source_dump": str(args.source_dump),
        "fixed_trajectory": True,
        "student_probability_source": (
            f"fixed-token rescoring ({args.student_scores})"
            if args.student_scores
            else "sampler rollout_log_probs (rollout temperature/top-p/top-k applied)"
        ),
        "student_high_conf_token_share_percent": float(100.0 * (frame["student_prob"] >= 0.9).mean()),
        "mean_student_prob": float(frame["student_prob"].mean()),
        "mean_sampler_prob": float(np.exp(frame["sampler_logprob"].clip(lower=-80.0, upper=0.0)).mean()),
        "num_sequences": len(sequence),
        "num_tokens": len(frame),
        "correct_sequences": int(sequence["correct"].sum()),
        "incorrect_sequences": int((~sequence["correct"]).sum()),
        "truncated_sequences": int(sequence["truncated"].sum()),
        "teachers": {},
    }
    for teacher_key in TEACHERS:
        item = dict(scale_summary[teacher_key])
        item["mean_abs_probability_gap"] = float(frame[f"{teacher_key}_abs_gap"].mean())
        high_bin = probability.loc[
            (probability["teacher_key"] == teacher_key) & (probability["bin"] == "0.9-1.0")
        ].iloc[0]
        outcome = discrimination.loc[
            (discrimination["teacher_key"] == teacher_key)
            & discrimination["signal"].isin(["vanilla", "bernoulli"])
        ].set_index("signal")
        item.update(
            {
                "vanilla_high_conf_mass_percent": float(high_bin["vanilla_mass_percent"]),
                "bernoulli_high_conf_mass_percent": float(high_bin["bernoulli_mass_percent"]),
                "bernoulli_minus_vanilla_high_conf_mass_pp": float(
                    high_bin["bernoulli_minus_vanilla_mass_pp"]
                ),
                "vanilla_correctness_auroc": float(outcome.loc["vanilla", "auroc"]),
                "bernoulli_correctness_auroc": float(outcome.loc["bernoulli", "auroc"]),
                "bernoulli_minus_vanilla_auroc": float(
                    outcome.loc["bernoulli", "auroc"] - outcome.loc["vanilla", "auroc"]
                ),
                "vanilla_standardized_margin": float(outcome.loc["vanilla", "standardized_margin"]),
                "bernoulli_standardized_margin": float(outcome.loc["bernoulli", "standardized_margin"]),
                "bernoulli_minus_vanilla_standardized_margin": float(
                    outcome.loc["bernoulli", "standardized_margin"]
                    - outcome.loc["vanilla", "standardized_margin"]
                ),
                "vanilla_within_problem_auroc": float(
                    outcome.loc["vanilla", "within_problem_pairwise_auroc"]
                ),
                "bernoulli_within_problem_auroc": float(
                    outcome.loc["bernoulli", "within_problem_pairwise_auroc"]
                ),
            }
        )
        summary["teachers"][teacher_key] = item
    plot_paths = create_plots(probability, discrimination, args.output_dir)
    summary["plots"] = plot_paths
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.md").write_text(markdown_report(summary, discrimination))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
