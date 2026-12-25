#!/usr/bin/env python3
"""Compute multi-K vocabulary overlap on one shared fixed-Base rollout set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


METHODS = ("vanilla", "geometry", "bernoulli", "sure", "power")
COMPARISONS = ("own_vs_base", "own_vs_teacher", "base_vs_teacher")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dump", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10, 20])
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise TypeError(f"Unsupported sample payload in {path}: {type(values)!r}")
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def load_score(path: Path, label: str, source_dump: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(f"Invalid score payload: {path}")
    if payload.get("model_label") != label:
        raise ValueError(f"Model label mismatch in {path}: {payload.get('model_label')!r}")
    if Path(payload.get("source_dump", "")).resolve() != source_dump.resolve():
        raise ValueError(f"Source dump mismatch in {path}")
    return payload


def sample_key(sample: Sample) -> str:
    values = array("I", (int(token) for token in sample.tokens))
    digest = hashlib.sha256(values.tobytes()).hexdigest()[:24]
    return f"{sample.index}:{len(sample.tokens)}:{digest}"


def overlap(left: list[int], right: list[int], k: int) -> float:
    return len(set(left[:k]) & set(right[:k])) / k


def main() -> None:
    args = parse_args()
    k_values = tuple(dict.fromkeys(args.k))
    if not k_values or min(k_values) <= 0:
        raise ValueError("All K values must be positive")

    samples = load_samples(args.source_dump)
    labels = ("base", "teacher", *METHODS)
    scores = {
        label: load_score(args.score_dir / f"{label}.pt", label, args.source_dump)
        for label in labels
    }
    maximum_available = min(int(payload.get("top_k", 0)) for payload in scores.values())
    if max(k_values) > maximum_available:
        raise ValueError(f"Requested K={max(k_values)} but scores contain only Top-{maximum_available}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=True,
    )
    special_ids = {int(token_id) for token_id in tokenizer.all_special_ids}
    sums: dict[tuple[str, str, int], float] = defaultdict(float)
    counts: dict[tuple[str, str, int], int] = defaultdict(int)

    for ordinal, sample in enumerate(samples):
        key = sample_key(sample)
        records = {label: scores[label]["records"].get(key) for label in labels}
        missing = [label for label, record in records.items() if record is None]
        if missing:
            raise ValueError(f"Sample {ordinal} is missing scores for: {missing}")
        length = int(sample.response_length)
        response_tokens = [int(token) for token in sample.tokens[-length:]] if length else []
        top_maps = {
            label: {
                int(position): [int(token_id) for token_id in token_ids]
                for position, token_ids in records[label]["topk_token_ids"].items()
            }
            for label in labels
        }
        common_positions = set.intersection(*(set(mapping) for mapping in top_maps.values()))
        for position in common_positions:
            if position >= length or response_tokens[position] in special_ids:
                continue
            for method in METHODS:
                pairs = {
                    "own_vs_base": (top_maps[method][position], top_maps["base"][position]),
                    "own_vs_teacher": (top_maps[method][position], top_maps["teacher"][position]),
                    "base_vs_teacher": (top_maps["base"][position], top_maps["teacher"][position]),
                }
                for comparison, (left, right) in pairs.items():
                    for k in k_values:
                        if len(left) < k or len(right) < k:
                            raise ValueError(
                                f"Incomplete Top-{k} row for sample {ordinal}, position {position}"
                            )
                        index = (method, comparison, k)
                        sums[index] += overlap(left, right, k)
                        counts[index] += 1

    rows = []
    for method in METHODS:
        for comparison in COMPARISONS:
            for k in k_values:
                index = (method, comparison, k)
                if not counts[index]:
                    raise RuntimeError(f"No positions for {index}")
                rows.append(
                    {
                        "method": method,
                        "comparison": comparison,
                        "k": k,
                        "overlap": sums[index] / counts[index],
                        "position_count": counts[index],
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("method", "comparison", "k", "overlap", "position_count"),
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output)

    provenance = {
        "setting": args.setting,
        "source_dump": str(args.source_dump),
        "tokenizer": str(args.tokenizer),
        "score_dir": str(args.score_dir),
        "methods": list(METHODS),
        "comparisons": list(COMPARISONS),
        "k_values": list(k_values),
        "num_samples": len(samples),
        "metric": "|TopK(left) intersect TopK(right)| / K, averaged over shared non-special positions",
        "csv": str(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
