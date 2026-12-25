#!/usr/bin/env python3
"""Cross-screen Base/Vanilla failures against saved Bernoulli successes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--base-vanilla-outputs", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def incorrect_complete(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        output
        for output in outputs
        if output.get("reward_value") == 0.0 and not output.get("truncated", False)
    ]


def preferred(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        outputs,
        key=lambda output: (
            int(output.get("response_length", 10**9)),
            int(output.get("repeat_index", 10**9)),
        ),
    )


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    candidates = {item["prompt_id"]: item for item in manifest["candidates"]}
    aligned = json.loads(args.base_vanilla_outputs.read_text(encoding="utf-8"))

    shortlist: list[dict[str, Any]] = []
    for prompt in aligned["prompts"]:
        candidate = candidates.get(prompt["prompt_id"])
        if candidate is None:
            continue
        base_wrong = incorrect_complete(prompt["outputs"]["base"])
        vanilla_wrong = incorrect_complete(prompt["outputs"]["vanilla"])
        if not base_wrong or not vanilla_wrong:
            continue
        chosen_base = preferred(base_wrong)
        chosen_vanilla = preferred(vanilla_wrong)
        shortlist.append(
            {
                **candidate,
                "base_num_wrong_complete": len(base_wrong),
                "vanilla_num_wrong_complete": len(vanilla_wrong),
                "base_wrong_repeat_index": chosen_base["repeat_index"],
                "base_wrong_response_length": chosen_base["response_length"],
                "base_wrong_response_text": chosen_base["response_text"],
                "vanilla_wrong_repeat_index": chosen_vanilla["repeat_index"],
                "vanilla_wrong_response_length": chosen_vanilla["response_length"],
                "vanilla_wrong_response_text": chosen_vanilla["response_text"],
            }
        )

    shortlist.sort(
        key=lambda item: (
            item["num_correct"],
            item["pass_rate"],
            item["base_wrong_response_length"] + item["vanilla_wrong_response_length"],
        )
    )
    by_dataset: dict[str, int] = {}
    for item in shortlist:
        by_dataset[item["dataset"]] = by_dataset.get(item["dataset"], 0) + 1

    payload = {
        "criterion": (
            "At least one complete reward-0 Base rollout, at least one complete "
            "reward-0 Vanilla rollout, and at least one saved reward-1 Bernoulli rollout."
        ),
        "counts_by_dataset": by_dataset,
        "shortlist": shortlist,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# OOD Bernoulli Case Shortlist",
        "",
        payload["criterion"],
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
    print(json.dumps(by_dataset, ensure_ascii=False, indent=2))
    print(f"shortlist_total={len(shortlist)}")


if __name__ == "__main__":
    main()
