#!/usr/bin/env python3
"""Compare whether Vanilla/Bernoulli rollouts are closer to base or teacher."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


DISPLAY = {
    "vanilla": "Vanilla OPD",
    "geometry": "Geometry-corrected OPD",
    "bernoulli": "Bernoulli OPD",
    "sure": "SuRe",
    "power": "PowerOPD (alpha=5, update-matched)",
    "power_reference": "PowerOPD (alpha=5, reference-recipe, step 1499)",
}
COLORS = {
    "vanilla": "#4472C4",
    "geometry": "#70AD47",
    "bernoulli": "#C55A11",
    "sure": "#A5A5A5",
    "power": "#8064A2",
    "power_reference": "#4BACC6",
}
BIN_LABELS = [f"{value / 10:.1f}–{(value + 1) / 10:.1f}" for value in range(10)]
TOP_K_VALUES = (1, 5, 10, 20)
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, metavar="METHOD:PATH")
    parser.add_argument("--score", action="append", required=True, metavar="METHOD:MODEL:PATH")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--fixed-analysis-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write JSON/CSV summaries without importing matplotlib.",
    )
    return parser.parse_args()


def split_value(value: str, count: int) -> list[str]:
    parts = value.split(":", count - 1)
    if len(parts) != count:
        raise ValueError(f"Expected {count} colon-separated fields: {value!r}")
    return parts


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def load_score(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(f"Invalid score payload: {path}")
    return payload


def sample_key(sample: Sample) -> str:
    import hashlib
    from array import array

    values = array("I", (int(token) for token in sample.tokens))
    digest = hashlib.sha256(values.tobytes()).hexdigest()[:24]
    return f"{sample.index}:{len(sample.tokens)}:{digest}"


def reward_value(sample: Sample) -> float | None:
    reward = sample.reward
    if isinstance(reward, (float, int)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            value = reward.get(key)
            if isinstance(value, (float, int)):
                return float(value)
    return None


def is_truncated(sample: Sample) -> bool:
    return str(getattr(sample.status, "value", sample.status)).lower() == "truncated"


def probability(log_probability: float) -> float:
    return min(1.0, max(0.0, math.exp(float(log_probability))))


def overlap(left: list[int], right: list[int], k: int) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    return len(left_set & right_set) / k


def bootstrap_ci(values: list[tuple[str, float]], repeats: int) -> tuple[float, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for group, value in values:
        grouped[group].append(value)
    group_means = np.asarray([np.mean(items) for items in grouped.values()], dtype=np.float64)
    if len(group_means) < 2 or repeats <= 0:
        value = float(np.mean(group_means)) if len(group_means) else float("nan")
        return value, value
    rng = np.random.default_rng(20261016)
    draws = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        selected = rng.integers(0, len(group_means), size=len(group_means))
        draws[index] = np.mean(group_means[selected])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def empty_bin() -> dict[str, float]:
    return {
        "count": 0.0,
        "direction_count": 0.0,
        "direction_agree": 0.0,
        "gap_reduction_sum": 0.0,
        "teacher_progress_sum": 0.0,
        "absolute_update_sum": 0.0,
        "initial_gap_sum": 0.0,
    }


def finalize_bin(method: str, index: int, values: dict[str, float], total: int) -> dict[str, Any]:
    count = int(values["count"])
    direction_count = int(values["direction_count"])
    return {
        "method": method,
        "probability_bin": BIN_LABELS[index],
        "token_count": count,
        "token_share_percent": 100.0 * count / total if total else 0.0,
        "direction_alignment_percent": (
            100.0 * values["direction_agree"] / direction_count if direction_count else None
        ),
        "mean_teacher_gap_reduction": values["gap_reduction_sum"] / count if count else None,
        "mean_signed_teacher_progress": values["teacher_progress_sum"] / count if count else None,
        "mean_absolute_update": values["absolute_update_sum"] / count if count else None,
        "mean_initial_teacher_gap": values["initial_gap_sum"] / count if count else None,
    }


def analyze_method(
    method: str,
    samples: list[Sample],
    scores: dict[str, dict[str, Any]],
    special_ids: set[int],
    bootstrap_samples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    required = ("base", "teacher", method)
    sequence_rows: list[dict[str, Any]] = []
    topk_sums: dict[tuple[str, int], float] = defaultdict(float)
    topk_counts: dict[tuple[str, int], int] = defaultdict(int)
    bins = [empty_bin() for _ in range(10)]
    total_tokens = 0
    bootstrap_values: list[tuple[str, float]] = []

    for ordinal, sample in enumerate(samples):
        key = sample_key(sample)
        records = {label: scores[label]["records"].get(key) for label in required}
        missing = [label for label, record in records.items() if record is None]
        if missing:
            raise ValueError(f"{method} sample {ordinal} missing scores: {missing}")
        length = int(sample.response_length)
        response_tokens = [int(token) for token in sample.tokens[-length:]] if length else []
        columns = {label: records[label]["chosen_log_probs"] for label in required}
        if any(len(values) != length for values in columns.values()):
            raise ValueError(f"{method} sample {ordinal}: score length mismatch")
        valid_positions = [index for index, token in enumerate(response_tokens) if token not in special_ids]
        if not valid_positions:
            continue
        means = {
            label: float(np.mean([float(columns[label][index]) for index in valid_positions]))
            for label in required
        }
        relative = means["teacher"] - means["base"]
        prompt_group = str(sample.index if sample.index is not None else ordinal // 4)
        bootstrap_values.append((prompt_group, relative))
        sequence_rows.append(
            {
                "method": method,
                "sample_ordinal": ordinal,
                "sample_index": sample.index,
                "response_length": length,
                "truncated": int(is_truncated(sample)),
                "reward": reward_value(sample),
                "base_nll": -means["base"],
                "teacher_nll": -means["teacher"],
                "own_nll": -means[method],
                "teacher_relative_loglikelihood": relative,
                "teacher_preferred": int(relative > 0),
            }
        )

        for position in valid_positions:
            p0 = probability(columns["base"][position])
            pt = probability(columns["teacher"][position])
            pm = probability(columns[method][position])
            teacher_direction = pt - p0
            update = pm - p0
            index = min(9, max(0, int(p0 * 10)))
            values = bins[index]
            values["count"] += 1
            values["gap_reduction_sum"] += abs(teacher_direction) - abs(pt - pm)
            values["teacher_progress_sum"] += math.copysign(update, teacher_direction) if abs(teacher_direction) > EPSILON else 0.0
            values["absolute_update_sum"] += abs(update)
            values["initial_gap_sum"] += abs(teacher_direction)
            if abs(teacher_direction) > EPSILON and abs(update) > EPSILON:
                values["direction_count"] += 1
                values["direction_agree"] += int((teacher_direction > 0) == (update > 0))
            total_tokens += 1

        top_maps = {
            label: {int(position): token_ids for position, token_ids in records[label]["topk_token_ids"].items()}
            for label in required
        }
        positions = set(top_maps["base"]) & set(top_maps["teacher"]) & set(top_maps[method])
        for position in positions:
            if position >= length or response_tokens[position] in special_ids:
                continue
            for k in TOP_K_VALUES:
                pairs = {
                    "own_vs_base": (top_maps[method][position], top_maps["base"][position]),
                    "own_vs_teacher": (top_maps[method][position], top_maps["teacher"][position]),
                    "base_vs_teacher": (top_maps["base"][position], top_maps["teacher"][position]),
                }
                for comparison, (left, right) in pairs.items():
                    if len(left) >= k and len(right) >= k:
                        topk_sums[(comparison, k)] += overlap(left, right, k)
                        topk_counts[(comparison, k)] += 1

    confidence_rows = [finalize_bin(method, index, values, total_tokens) for index, values in enumerate(bins)]
    topk_rows = [
        {
            "method": method,
            "comparison": comparison,
            "k": k,
            "overlap": topk_sums[(comparison, k)] / topk_counts[(comparison, k)],
            "position_count": topk_counts[(comparison, k)],
        }
        for comparison in ("own_vs_base", "own_vs_teacher", "base_vs_teacher")
        for k in TOP_K_VALUES
        if topk_counts[(comparison, k)]
    ]
    relative_values = [row["teacher_relative_loglikelihood"] for row in sequence_rows]
    rewards = [row["reward"] for row in sequence_rows if row["reward"] is not None]
    ci_low, ci_high = bootstrap_ci(bootstrap_values, bootstrap_samples)
    summary = {
        "method": method,
        "model": DISPLAY.get(method, method),
        "num_responses": len(sequence_rows),
        "mean_response_length": float(np.mean([row["response_length"] for row in sequence_rows])),
        "truncation_percent": 100.0 * np.mean([row["truncated"] for row in sequence_rows]),
        "accuracy_percent": 100.0 * np.mean(rewards) if rewards else None,
        "mean_base_nll": float(np.mean([row["base_nll"] for row in sequence_rows])),
        "mean_teacher_nll": float(np.mean([row["teacher_nll"] for row in sequence_rows])),
        "mean_own_nll": float(np.mean([row["own_nll"] for row in sequence_rows])),
        "mean_teacher_relative_loglikelihood": float(np.mean(relative_values)),
        "median_teacher_relative_loglikelihood": float(np.median(relative_values)),
        "teacher_relative_loglikelihood_prompt_bootstrap_95ci": [ci_low, ci_high],
        "teacher_preferred_response_percent": 100.0 * np.mean([row["teacher_preferred"] for row in sequence_rows]),
        "analyzed_non_special_tokens": total_tokens,
    }
    return summary, sequence_rows, confidence_rows, topk_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(
    output_dir: Path,
    methods: tuple[str, ...],
    summaries: list[dict[str, Any]],
    sequence_rows: list[dict[str, Any]],
    confidence_rows: list[dict[str, Any]],
    topk_rows: list[dict[str, Any]],
) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13})
    data = [
        [row["teacher_relative_loglikelihood"] for row in sequence_rows if row["method"] == method]
        for method in methods
    ]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    boxes = axis.boxplot(
        data,
        labels=[DISPLAY.get(item, item) for item in methods],
        showfliers=False,
        patch_artist=True,
    )
    for box, method in zip(boxes["boxes"], methods, strict=True):
        box.set_facecolor(COLORS.get(method, "#4472C4"))
        box.set_alpha(0.55)
    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set_ylabel(r"Teacher-relative rollout log-likelihood  $E[\log p_T-\log p_{S_0}]$")
    axis.set_title("Are trained-policy rollouts more likely under the teacher?")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"01_teacher_relative_rollout_likelihood.{suffix}", dpi=220)
    plt.close(figure)

    column_count = min(3, len(methods))
    row_count = math.ceil(len(methods) / column_count)
    figure, axes_grid = plt.subplots(
        row_count,
        column_count,
        figsize=(5.3 * column_count, 4.2 * row_count),
        sharey=True,
        squeeze=False,
    )
    axes = list(axes_grid.flat)
    for axis, method in zip(axes, methods, strict=False):
        for comparison, label, style in (
            ("own_vs_base", "trained vs base", "--o"),
            ("own_vs_teacher", "trained vs teacher", "-o"),
            ("base_vs_teacher", "base vs teacher", ":s"),
        ):
            rows = sorted(
                (row for row in topk_rows if row["method"] == method and row["comparison"] == comparison),
                key=lambda row: row["k"],
            )
            axis.plot([row["k"] for row in rows], [row["overlap"] for row in rows], style, label=label)
        axis.set_title(DISPLAY.get(method, method))
        axis.set_xlabel("K")
        axis.set_xticks(TOP_K_VALUES)
        axis.grid(alpha=0.25)
    for axis in axes[len(methods) :]:
        axis.set_visible(False)
    for row in range(row_count):
        axes[row * column_count].set_ylabel("Top-K vocabulary overlap")
    axes[min(len(methods), column_count) - 1].legend(frameon=False)
    figure.suptitle("Distributional overlap on identical on-policy prefixes")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"02_topk_overlap.{suffix}", dpi=220)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    x = np.arange(10)
    for method in methods:
        rows = [row for row in confidence_rows if row["method"] == method]
        color = COLORS.get(method, None)
        axes[0].plot(x, [row["direction_alignment_percent"] for row in rows], "-o", color=color, label=DISPLAY.get(method, method))
        axes[1].plot(x, [row["mean_teacher_gap_reduction"] for row in rows], "-o", color=color)
        axes[2].plot(x, [row["mean_absolute_update"] for row in rows], "-o", color=color)
    axes[0].set_ylabel("Teacher-direction alignment (%)")
    axes[1].set_ylabel(r"Mean reduction in $|p_T-p|$")
    axes[2].set_ylabel(r"Mean $|p_M-p_{S_0}|$")
    for axis in axes:
        axis.set_xlabel(r"Base-student confidence $p_{S_0}(y_t)$")
        axis.set_xticks(x, BIN_LABELS, rotation=45, ha="right")
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    figure.suptitle("How each objective changes decoding behavior across confidence bins")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"03_teacher_direction_by_confidence.{suffix}", dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    source_paths = {method: Path(path) for method, path in (split_value(value, 2) for value in args.source)}
    score_paths = {
        (method, model): Path(path)
        for method, model, path in (split_value(value, 3) for value in args.score)
    }
    methods = tuple(source_paths)
    if not methods:
        raise ValueError("At least one --source is required")
    for method in methods:
        if method not in source_paths:
            raise ValueError(f"Missing source for {method}")
        for model in ("base", "teacher", method):
            if (method, model) not in score_paths:
                raise ValueError(f"Missing score {method}:{model}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    summaries: list[dict[str, Any]] = []
    sequence_rows: list[dict[str, Any]] = []
    confidence_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {}
    for method in methods:
        samples = load_samples(source_paths[method])
        loaded_scores = {
            model: load_score(score_paths[(method, model)]) for model in ("base", "teacher", method)
        }
        summary, current_sequences, current_confidence, current_topk = analyze_method(
            method,
            samples,
            loaded_scores,
            special_ids,
            args.bootstrap_samples,
        )
        summaries.append(summary)
        sequence_rows.extend(current_sequences)
        confidence_rows.extend(current_confidence)
        topk_rows.extend(current_topk)
        provenance[method] = {
            "source_dump": str(source_paths[method]),
            "score_files": {model: str(score_paths[(method, model)]) for model in loaded_scores},
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "sequence_metrics.csv", sequence_rows)
    write_csv(args.output_dir / "confidence_bin_metrics.csv", confidence_rows)
    write_csv(args.output_dir / "topk_overlap.csv", topk_rows)
    payload: dict[str, Any] = {
        "dataset": "AIME24",
        "rollouts_per_prompt": 4,
        "comparison": " vs ".join(DISPLAY.get(method, method) for method in methods),
        "trajectory_metric": "mean_t(log p_teacher(y_t|prefix) - log p_base(y_t|prefix))",
        "positive_trajectory_metric_means": "rollout is more likely under teacher than initial student",
        "topk_values": list(TOP_K_VALUES),
        "summaries": summaries,
        "provenance": provenance,
    }
    if args.fixed_analysis_json and args.fixed_analysis_json.exists():
        payload["existing_fixed_base_rollout_analysis"] = str(args.fixed_analysis_json)
    (args.output_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if not args.skip_plots:
        plots(args.output_dir, methods, summaries, sequence_rows, confidence_rows, topk_rows)

    lines = [
        "# Multi-method rollout-policy closeness",
        "",
        "Positive teacher-relative log-likelihood means the generated trajectory is more likely under the 4B teacher than under the initial 1.7B student.",
        "",
        "| Method | AIME24 accuracy | Mean length | Truncation | Teacher-relative LL | 95% prompt-bootstrap CI | Teacher-preferred rollouts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        ci = row["teacher_relative_loglikelihood_prompt_bootstrap_95ci"]
        lines.append(
            f"| {row['model']} | {row['accuracy_percent']:.2f}% | {row['mean_response_length']:.0f} | "
            f"{row['truncation_percent']:.2f}% | {row['mean_teacher_relative_loglikelihood']:.5f} | "
            f"[{ci[0]:.5f}, {ci[1]:.5f}] | {row['teacher_preferred_response_percent']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "Interpretation guardrail: an objective can redistribute token-level learning signal without minimizing global distance to the teacher. Confidence-stratified teacher-direction movement is the more mechanism-facing test.",
        ]
    )
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
