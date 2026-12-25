#!/usr/bin/env python3
"""Intersect saved Base failures, HF Vanilla failures, and Bernoulli successes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--base-outputs", type=Path, required=True)
    parser.add_argument("--vanilla-outputs", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def wrong(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        output
        for output in outputs
        if output.get("reward_value") == 0.0 and not output.get("truncated", False)
    ]


def shortest(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        outputs,
        key=lambda output: (
            int(output.get("response_length") or 10**9),
            int(output.get("repeat_index", 10**9)),
        ),
    )


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    candidates = {item["prompt_id"]: item for item in manifest["candidates"]}
    base = json.loads(args.base_outputs.read_text(encoding="utf-8"))
    vanilla = json.loads(args.vanilla_outputs.read_text(encoding="utf-8"))

    base_by_id = {prompt["prompt_id"]: prompt for prompt in base["prompts"]}
    vanilla_by_id = {
        prompt["case_metadata"]["prompt_id"]: prompt for prompt in vanilla["prompts"]
    }
    shortlist: list[dict[str, Any]] = []
    for prompt_id, candidate in candidates.items():
        base_prompt = base_by_id.get(prompt_id)
        vanilla_prompt = vanilla_by_id.get(prompt_id)
        if base_prompt is None or vanilla_prompt is None:
            continue
        base_wrong = wrong(base_prompt["outputs"]["base"])
        vanilla_wrong = wrong(vanilla_prompt["outputs"])
        if not base_wrong or not vanilla_wrong:
            continue
        selected_base = shortest(base_wrong)
        selected_vanilla = shortest(vanilla_wrong)
        shortlist.append(
            {
                **candidate,
                "base_num_wrong_complete": len(base_wrong),
                "vanilla_num_wrong_complete": len(vanilla_wrong),
                "base_wrong_repeat_index": selected_base["repeat_index"],
                "base_wrong_response_length": selected_base["response_length"],
                "base_wrong_response_text": selected_base["response_text"],
                "vanilla_wrong_repeat_index": selected_vanilla["repeat_index"],
                "vanilla_wrong_response_length": selected_vanilla["response_length"],
                "vanilla_wrong_response_text": selected_vanilla["response_text"],
            }
        )

    shortlist.sort(
        key=lambda item: (
            item["num_correct"],
            item["pass_rate"],
            item["base_wrong_response_length"] + item["vanilla_wrong_response_length"],
        )
    )
    counts: dict[str, int] = {}
    for item in shortlist:
        counts[item["dataset"]] = counts.get(item["dataset"], 0) + 1

    payload = {
        "criterion": "complete Base wrong + complete Vanilla wrong + saved Bernoulli correct",
        "counts_by_dataset": counts,
        "shortlist": shortlist,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# OOD outcome shortlist",
        "",
        "These are outcome-level candidates, not yet token-level closed-loop cases.",
        "",
        "| Dataset | Prompt order | Bernoulli pass | Base wrong | Vanilla wrong | Label |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in shortlist:
        label = str(item["label"]).replace("|", "\\|")
        lines.append(
            f"| {item['dataset']} | {item['prompt_order']} | "
            f"{item['num_correct']}/{item['num_rollouts']} | "
            f"{item['base_num_wrong_complete']}/4 | "
            f"{item['vanilla_num_wrong_complete']}/4 | {label} |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    print(f"shortlist_total={len(shortlist)}")


if __name__ == "__main__":
    main()
