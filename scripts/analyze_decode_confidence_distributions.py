#!/usr/bin/env python3
"""Compare on-policy sampled-token confidence distributions across models."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


BIN_LABELS = [f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="KEY:LABEL:DUMP",
        help="model key, display label, and eval dump; repeat in plotting order",
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_model(value: str) -> tuple[str, str, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --model value {value!r}; expected KEY:LABEL:DUMP")
    return parts[0], parts[1], Path(parts[2])


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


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


def summarize_model(
    key: str,
    label: str,
    path: Path,
    special_ids: set[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples = load_samples(path)
    counts = [0] * 10
    valid_tokens = 0
    excluded_special_tokens = 0
    confidence_sum = 0.0
    lengths: list[int] = []
    rewards: list[float] = []
    truncated = 0

    for sample in samples:
        response_length = int(sample.response_length)
        log_probs = sample.rollout_log_probs
        if log_probs is None:
            raise ValueError(f"{path}: sample {sample.index} has no rollout_log_probs")
        if len(log_probs) != response_length:
            raise ValueError(
                f"{path}: sample {sample.index} rollout_log_probs={len(log_probs)} "
                f"but response_length={response_length}"
            )
        response_tokens = [int(token) for token in sample.tokens[-response_length:]] if response_length else []
        lengths.append(response_length)
        if getattr(sample.status, "value", sample.status) == "truncated":
            truncated += 1
        reward = reward_value(sample)
        if reward is not None:
            rewards.append(reward)

        for token, log_prob in zip(response_tokens, log_probs, strict=True):
            if token in special_ids:
                excluded_special_tokens += 1
                continue
            value = float(log_prob)
            if not math.isfinite(value):
                continue
            probability = min(1.0, max(0.0, math.exp(value)))
            bin_index = min(9, max(0, int(probability * 10)))
            counts[bin_index] += 1
            valid_tokens += 1
            confidence_sum += probability

    summary = {
        "model_key": key,
        "model": label,
        "dump": str(path),
        "num_responses": len(samples),
        "valid_generated_tokens": valid_tokens,
        "excluded_special_tokens": excluded_special_tokens,
        "mean_response_length": sum(lengths) / len(lengths) if lengths else None,
        "total_response_tokens": sum(lengths),
        "truncation_percent": 100.0 * truncated / len(samples) if samples else None,
        "accuracy_percent": 100.0 * sum(rewards) / len(rewards) if rewards else None,
        "mean_sampled_token_confidence": confidence_sum / valid_tokens if valid_tokens else None,
        "pS_ge_0.9_percent": 100.0 * counts[9] / valid_tokens if valid_tokens else None,
        "pS_lt_0.5_percent": 100.0 * sum(counts[:5]) / valid_tokens if valid_tokens else None,
    }
    bins = [
        {
            "model_key": key,
            "model": label,
            "probability_bin": BIN_LABELS[index],
            "token_count": counts[index],
            "token_share_percent": 100.0 * counts[index] / valid_tokens if valid_tokens else 0.0,
            "mean_tokens_per_response": counts[index] / len(samples) if samples else 0.0,
        }
        for index in range(10)
    ]
    return summary, bins


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    special_ids = {int(token) for token in tokenizer.all_special_ids}

    summaries: list[dict[str, Any]] = []
    bins: list[dict[str, Any]] = []
    for value in args.model:
        key, label, path = parse_model(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        summary, model_bins = summarize_model(key, label, path, special_ids)
        summaries.append(summary)
        bins.extend(model_bins)

    base_rows = {row["probability_bin"]: row for row in bins if row["model_key"] == "base"}
    if len(base_rows) != 10:
        raise ValueError("A model with key 'base' is required")
    for row in bins:
        base = base_rows[row["probability_bin"]]
        row["token_share_delta_vs_base_pp"] = row["token_share_percent"] - base["token_share_percent"]
        row["mean_token_count_delta_vs_base"] = (
            row["mean_tokens_per_response"] - base["mean_tokens_per_response"]
        )

    write_csv(args.output_dir / "confidence_bins.csv", bins)
    write_csv(args.output_dir / "model_summary.csv", summaries)
    metadata = {
        "dataset": "AIME24",
        "confidence": "exp(rollout-engine sampled-token log probability)",
        "special_tokens_excluded": sorted(special_ids),
        "models": summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
