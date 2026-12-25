#!/usr/bin/env python3
"""Compare model confidence on identical saved trajectories and prefixes."""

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
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="KEY:DISPLAY:SCORE_LABEL:PATH",
        help="Rescored model; repeat in output/plotting order.",
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_model(value: str) -> tuple[str, str, str, Path]:
    parts = value.split(":", 3)
    if len(parts) != 4:
        raise ValueError(f"Invalid --model {value!r}; expected KEY:DISPLAY:SCORE_LABEL:PATH")
    return parts[0], parts[1], parts[2], Path(parts[3])


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise TypeError(f"Unsupported payload in {path}: {type(values)!r}")
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def sample_key(sample: Sample) -> tuple[int | None, tuple[int, ...]]:
    return sample.index, tuple(int(token) for token in sample.tokens)


def probability(log_probability: float) -> float:
    return min(1.0, max(0.0, math.exp(float(log_probability))))


def bin_index(value: float) -> int:
    return min(9, max(0, int(value * 10)))


def empty_accumulator() -> dict[str, float]:
    return {
        "count": 0.0,
        "probability_sum": 0.0,
        "delta_sum": 0.0,
        "absolute_update_sum": 0.0,
        "direction_count": 0.0,
        "direction_agree": 0.0,
        "gap_before_sum": 0.0,
        "gap_after_sum": 0.0,
        "gap_reduction_sum": 0.0,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    specifications = [parse_model(value) for value in args.model]
    if len({key for key, _, _, _ in specifications}) != len(specifications):
        raise ValueError("Model keys must be unique")
    source = load_samples(args.source)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=True,
    )
    special_ids = {int(token) for token in tokenizer.all_special_ids}

    score_maps: dict[str, tuple[str, str, dict[tuple[int | None, tuple[int, ...]], Sample], Path]] = {}
    for key, display, label, path in specifications:
        if not path.is_file():
            raise FileNotFoundError(path)
        score_maps[key] = (display, label, {sample_key(item): item for item in load_samples(path)}, path)

    displays = {"base": "Base", **{key: display for key, display, _, _ in specifications}}
    method_order = ["base", *[key for key, _, _, _ in specifications]]
    confidence_bins = {key: [empty_accumulator() for _ in range(10)] for key in method_order}
    base_bins = {key: [empty_accumulator() for _ in range(10)] for key in method_order}
    totals = {key: empty_accumulator() for key in method_order}
    excluded_special = 0
    valid_tokens = 0

    for sample in source:
        scores = getattr(sample, "probe_scores", {}) or {}
        if "base" not in scores or "teacher" not in scores:
            raise ValueError(f"Source sample {sample.index} lacks base/teacher scores")
        length = int(sample.response_length)
        response_tokens = [int(token) for token in sample.tokens[-length:]] if length else []
        base_values = scores["base"]["chosen_log_probs"]
        teacher_values = scores["teacher"]["chosen_log_probs"]
        if len(base_values) != length or len(teacher_values) != length:
            raise ValueError(f"Source score length mismatch for sample {sample.index}")

        method_values: dict[str, list[float]] = {"base": base_values}
        key_value = sample_key(sample)
        for key, (_, label, by_sample, _) in score_maps.items():
            peer = by_sample.get(key_value)
            if peer is None:
                raise ValueError(f"{key}: fixed sample missing for index={sample.index}")
            peer_scores = getattr(peer, "probe_scores", {}) or {}
            if label not in peer_scores:
                raise ValueError(f"{key}: score label {label!r} missing for sample {sample.index}")
            values = peer_scores[label]["chosen_log_probs"]
            if len(values) != length:
                raise ValueError(f"{key}: score length mismatch for sample {sample.index}")
            method_values[key] = values

        for position, token in enumerate(response_tokens):
            if token in special_ids:
                excluded_special += 1
                continue
            logp0 = float(base_values[position])
            logpt = float(teacher_values[position])
            if not math.isfinite(logp0) or not math.isfinite(logpt):
                continue
            p0 = probability(logp0)
            pt = probability(logpt)
            teacher_direction = pt - p0
            initial_gap = abs(teacher_direction)
            p0_bin = bin_index(p0)
            valid_tokens += 1

            for key in method_order:
                logpm = float(method_values[key][position])
                if not math.isfinite(logpm):
                    raise ValueError(f"{key}: non-finite score at sample {sample.index}, position {position}")
                pm = probability(logpm)
                update = pm - p0
                final_gap = abs(pt - pm)
                own_bin = bin_index(pm)

                confidence = confidence_bins[key][own_bin]
                confidence["count"] += 1
                confidence["probability_sum"] += pm

                for accumulator in (base_bins[key][p0_bin], totals[key]):
                    accumulator["count"] += 1
                    accumulator["probability_sum"] += pm
                    accumulator["delta_sum"] += update
                    accumulator["absolute_update_sum"] += abs(update)
                    accumulator["gap_before_sum"] += initial_gap
                    accumulator["gap_after_sum"] += final_gap
                    accumulator["gap_reduction_sum"] += initial_gap - final_gap
                    if abs(teacher_direction) > EPSILON and abs(update) > EPSILON:
                        accumulator["direction_count"] += 1
                        accumulator["direction_agree"] += int((teacher_direction > 0) == (update > 0))

    fixed_rows: list[dict[str, Any]] = []
    base_counts = [int(item["count"]) for item in confidence_bins["base"]]
    for key in method_order:
        for index, values in enumerate(confidence_bins[key]):
            count = int(values["count"])
            share = 100.0 * count / valid_tokens if valid_tokens else 0.0
            base_share = 100.0 * base_counts[index] / valid_tokens if valid_tokens else 0.0
            fixed_rows.append(
                {
                    "model_key": key,
                    "model": displays[key],
                    "probability_bin": BIN_LABELS[index],
                    "token_count": count,
                    "token_share_percent": share,
                    "mean_probability_in_bin": values["probability_sum"] / count if count else None,
                    "token_share_delta_vs_base_pp": share - base_share,
                }
            )

    update_rows: list[dict[str, Any]] = []
    for key in method_order:
        for index, values in enumerate(base_bins[key]):
            count = int(values["count"])
            direction_count = int(values["direction_count"])
            update_rows.append(
                {
                    "model_key": key,
                    "model": displays[key],
                    "base_probability_bin": BIN_LABELS[index],
                    "token_count": count,
                    "token_share_percent": 100.0 * count / valid_tokens if valid_tokens else 0.0,
                    "mean_model_probability": values["probability_sum"] / count if count else None,
                    "mean_probability_delta_vs_base": values["delta_sum"] / count if count else None,
                    "mean_absolute_probability_update": values["absolute_update_sum"] / count if count else None,
                    "direction_alignment_percent": (
                        100.0 * values["direction_agree"] / direction_count if direction_count else None
                    ),
                    "mean_teacher_gap_reduction": values["gap_reduction_sum"] / count if count else None,
                    "mean_teacher_gap_before": values["gap_before_sum"] / count if count else None,
                    "mean_teacher_gap_after": values["gap_after_sum"] / count if count else None,
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for key in method_order:
        values = totals[key]
        count = int(values["count"])
        direction_count = int(values["direction_count"])
        counts = [int(item["count"]) for item in confidence_bins[key]]
        summary_rows.append(
            {
                "model_key": key,
                "model": displays[key],
                "token_count": count,
                "mean_fixed_token_confidence": values["probability_sum"] / count if count else None,
                "p_ge_0.9_percent": 100.0 * counts[9] / count if count else None,
                "p_lt_0.5_percent": 100.0 * sum(counts[:5]) / count if count else None,
                "mean_probability_delta_vs_base": values["delta_sum"] / count if count else None,
                "mean_absolute_probability_update": values["absolute_update_sum"] / count if count else None,
                "direction_alignment_percent": (
                    100.0 * values["direction_agree"] / direction_count if direction_count else None
                ),
                "mean_teacher_gap_reduction": values["gap_reduction_sum"] / count if count else None,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "fixed_confidence_bins.csv", fixed_rows)
    write_csv(args.output_dir / "fixed_base_bin_updates.csv", update_rows)
    write_csv(args.output_dir / "fixed_model_summary.csv", summary_rows)
    metadata = {
        "dataset": "AIME24",
        "analysis": "fixed-state rescoring of identical Base-student trajectories, prefixes, and sampled tokens",
        "source": str(args.source),
        "num_responses": len(source),
        "valid_non_special_tokens": valid_tokens,
        "excluded_special_tokens": excluded_special,
        "models": summary_rows,
        "score_files": {key: str(path) for key, _, _, path in specifications},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
