#!/usr/bin/env python3
"""Extract paired Qwen-4B-setting cases where Bernoulli fixes Base/Vanilla errors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--vanilla", type=Path, required=True)
    parser.add_argument("--bernoulli", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def reward(sample: Sample) -> float:
    value = sample.reward
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            if isinstance(value.get(key), (int, float)):
                return float(value[key])
    return 0.0


def problem_key(sample: Sample) -> str:
    return json.dumps(
        {"prompt": sample.prompt, "label": sample.label},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def response_text(sample: Sample, tokenizer: Any) -> str:
    if isinstance(sample.response, str) and sample.response:
        return sample.response
    length = int(sample.response_length)
    return tokenizer.decode(sample.tokens[-length:], skip_special_tokens=False) if length else ""


def clean_prompt(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if "<|im_start|>user\n" in text:
        text = text.split("<|im_start|>user\n", 1)[1]
    if "<|im_end|>" in text:
        text = text.split("<|im_end|>", 1)[0]
    return text.strip()


def group(samples: list[Sample]) -> dict[str, list[Sample]]:
    output: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        output[problem_key(sample)].append(sample)
    for values in output.values():
        values.sort(key=lambda item: int(item.index if item.index is not None else -1))
    return output


def sample_record(sample: Sample, tokenizer: Any) -> dict[str, Any]:
    return {
        "sample_index": sample.index,
        "correct": bool(reward(sample) > 0.0),
        "reward": reward(sample),
        "response_length": int(sample.response_length),
        "status": str(getattr(sample.status, "value", sample.status)),
        "response": response_text(sample, tokenizer),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["case_type"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    grouped = {name: group(load(path)) for name, path in {
        "base": args.base,
        "vanilla": args.vanilla,
        "bernoulli": args.bernoulli,
    }.items()}
    keys = set(grouped["base"]) & set(grouped["vanilla"]) & set(grouped["bernoulli"])
    if any(set(values) != keys for values in grouped.values()):
        raise ValueError("Base, Vanilla, and Bernoulli do not contain the same problem set")

    cases: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    problem_rows: list[dict[str, Any]] = []
    for problem_ordinal, key in enumerate(sorted(keys)):
        by_model = {name: grouped[name][key] for name in grouped}
        counts = {name: len(values) for name, values in by_model.items()}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Unequal sample counts for problem {problem_ordinal}: {counts}")
        prompt = clean_prompt(by_model["base"][0].prompt)
        label = by_model["base"][0].label
        correct_counts = {
            name: sum(reward(sample) > 0.0 for sample in values) for name, values in by_model.items()
        }
        problem_rows.append({
            "problem_ordinal": problem_ordinal,
            "label": label,
            "base_correct_count": correct_counts["base"],
            "vanilla_correct_count": correct_counts["vanilla"],
            "bernoulli_correct_count": correct_counts["bernoulli"],
            "base_all_wrong_bernoulli_any_correct": int(correct_counts["base"] == 0 and correct_counts["bernoulli"] > 0),
            "vanilla_all_wrong_bernoulli_any_correct": int(correct_counts["vanilla"] == 0 and correct_counts["bernoulli"] > 0),
            "prompt": prompt.replace("\n", " "),
        })
        for slot in range(counts["base"]):
            bernoulli = by_model["bernoulli"][slot]
            if reward(bernoulli) <= 0.0:
                continue
            for reference in ("vanilla", "base"):
                peer = by_model[reference][slot]
                if reward(peer) > 0.0:
                    continue
                case_type = f"{reference}_wrong_bernoulli_correct"
                case_id = f"p{problem_ordinal:02d}-s{slot}-{reference}-to-bernoulli"
                case = {
                    "case_id": case_id,
                    "case_type": case_type,
                    "problem_ordinal": problem_ordinal,
                    "sample_slot": slot,
                    "prompt": prompt,
                    "label": label,
                    "reference": sample_record(peer, tokenizer),
                    "bernoulli": sample_record(bernoulli, tokenizer),
                    "all_samples": {
                        name: [sample_record(sample, tokenizer) for sample in values]
                        for name, values in by_model.items()
                    },
                }
                cases.append(case)
                rows.append({
                    "case_id": case_id,
                    "case_type": case_type,
                    "problem_ordinal": problem_ordinal,
                    "sample_slot": slot,
                    "label": label,
                    "reference_length": int(peer.response_length),
                    "bernoulli_length": int(bernoulli.response_length),
                    "length_delta": int(bernoulli.response_length) - int(peer.response_length),
                    "reference_sample_index": peer.index,
                    "bernoulli_sample_index": bernoulli.index,
                    "reference_all_four_wrong": int(correct_counts[reference] == 0),
                    "bernoulli_correct_count": correct_counts["bernoulli"],
                    "prompt": prompt.replace("\n", " "),
                })

    rows.sort(
        key=lambda row: (
            row["case_type"],
            -row["reference_all_four_wrong"],
            -row["length_delta"],
            row["problem_ordinal"],
            row["sample_slot"],
        )
    )
    case_order = {row["case_id"]: index for index, row in enumerate(rows)}
    cases.sort(key=lambda item: case_order[item["case_id"]])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "candidate_pairs.csv", rows)
    write_csv(args.output_dir / "problem_correctness.csv", problem_rows)
    (args.output_dir / "candidate_pairs.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "dataset": "AIME24",
        "samples_per_problem": 4,
        "models": {
            "base": str(args.base),
            "vanilla": str(args.vanilla),
            "bernoulli": str(args.bernoulli),
        },
        "num_problems": len(keys),
        "paired_case_counts": {
            name: sum(row["case_type"] == name for row in rows)
            for name in ("vanilla_wrong_bernoulli_correct", "base_wrong_bernoulli_correct")
        },
        "strong_problem_counts": {
            "vanilla_all_wrong_bernoulli_any_correct": sum(row["vanilla_all_wrong_bernoulli_any_correct"] for row in problem_rows),
            "base_all_wrong_bernoulli_any_correct": sum(row["base_all_wrong_bernoulli_any_correct"] for row in problem_rows),
        },
    }
    (args.output_dir / "candidate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
