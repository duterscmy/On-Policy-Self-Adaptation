#!/usr/bin/env python3
"""Select difficult prompts with at least one correct Bernoulli rollout.

The input is the portable text JSON produced by
``export_aligned_rollout_json.py``.  Selection prefers prompts with a low but
non-zero empirical pass rate, then a short correct rollout.  The emitted JSONL
uses Slime's standard ``prompt``/``label`` schema and can be evaluated by the
existing benchmark runner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="DATASET:PATH",
        help="dataset name and exported aligned_on_policy_outputs_text.json",
    )
    parser.add_argument("--limit-per-dataset", type=int, default=16)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    return parser.parse_args()


def split_source(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition(":")
    if not separator or not name or not path:
        raise ValueError(f"invalid --source {value!r}; expected DATASET:PATH")
    return name, Path(path)


def is_correct(output: dict[str, Any]) -> bool:
    reward = output.get("reward_value")
    return isinstance(reward, (int, float)) and float(reward) > 0.0


def main() -> None:
    args = parse_args()
    selected: list[dict[str, Any]] = []
    dataset_summaries: dict[str, dict[str, int]] = {}

    for dataset, path in map(split_source, args.source):
        payload = json.loads(path.read_text(encoding="utf-8"))
        candidates: list[dict[str, Any]] = []
        for prompt in payload["prompts"]:
            outputs = prompt["outputs"]["bernoulli"]
            correct = [output for output in outputs if is_correct(output)]
            if not correct or len(correct) == len(outputs):
                continue
            preferred = min(
                correct,
                key=lambda output: (
                    bool(output.get("truncated")),
                    int(output.get("response_length", 10**9)),
                    int(output.get("repeat_index", 10**9)),
                ),
            )
            candidates.append(
                {
                    "dataset": dataset,
                    "prompt_order": prompt["prompt_order"],
                    "prompt_id": prompt["prompt_id"],
                    "question": prompt["question"],
                    "prompt": prompt["prompt"],
                    "label": prompt["label"],
                    "num_rollouts": len(outputs),
                    "num_correct": len(correct),
                    "pass_rate": len(correct) / len(outputs),
                    "bernoulli_correct_repeat_index": preferred["repeat_index"],
                    "bernoulli_correct_response_length": preferred["response_length"],
                    "bernoulli_correct_response_text": preferred["response_text"],
                }
            )

        candidates.sort(
            key=lambda item: (
                item["num_correct"],
                item["pass_rate"],
                item["bernoulli_correct_response_length"],
                item["prompt_order"],
            )
        )
        chosen = candidates[: args.limit_per_dataset]
        selected.extend(chosen)
        dataset_summaries[dataset] = {
            "eligible": len(candidates),
            "selected": len(chosen),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {"dataset_summaries": dataset_summaries, "candidates": selected},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for item in selected:
            handle.write(
                json.dumps(
                    {
                        "prompt": item["prompt"],
                        "label": item["label"],
                        "case_metadata": {
                            "dataset": item["dataset"],
                            "prompt_order": item["prompt_order"],
                            "prompt_id": item["prompt_id"],
                            "bernoulli_correct_repeat_index": item[
                                "bernoulli_correct_repeat_index"
                            ],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(json.dumps(dataset_summaries, ensure_ascii=False, indent=2))
    print(f"selected_total={len(selected)}")
    print(f"json={args.output_json}")
    print(f"jsonl={args.output_jsonl}")


if __name__ == "__main__":
    main()
