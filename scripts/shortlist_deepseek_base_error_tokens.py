#!/usr/bin/env python3
"""Shortlist high-confidence teacher-opposed tokens in wrong DeepSeek Base rollouts."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-base-prob", type=float, default=0.9)
    parser.add_argument("--max-teacher-prob", type=float, default=0.5)
    parser.add_argument("--max-vanilla-suppression", type=float, default=0.02)
    parser.add_argument("--min-bernoulli-suppression", type=float, default=0.2)
    parser.add_argument("--max-relative-position", type=float, default=0.95)
    parser.add_argument("--per-sample", type=int, default=8)
    parser.add_argument("--global-limit", type=int, default=300)
    parser.add_argument("--context-tokens", type=int, default=32)
    parser.add_argument("--max-response-len", type=int, default=16384)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def reward_value(sample: Sample) -> float:
    reward = sample.reward
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "math", "accuracy", "acc"):
            value = reward.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return 0.0


def clean_prompt(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if "<|im_start|>user\n" in text:
        text = text.split("<|im_start|>user\n", 1)[1]
    if "<|im_end|>" in text:
        text = text.split("<|im_end|>", 1)[0]
    return text.strip()


def status_text(sample: Sample) -> str:
    status = getattr(sample, "status", "")
    return str(getattr(status, "value", status))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("sample_index\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    samples = load_samples(args.source)
    wrong_complete = 0
    samples_with_candidates = 0
    all_rows: list[dict[str, Any]] = []

    for ordinal, sample in enumerate(samples):
        length = int(sample.response_length)
        truncated = "trunc" in status_text(sample).lower() or length >= args.max_response_len
        if reward_value(sample) > 0.0 or truncated or length <= 0:
            continue
        wrong_complete += 1
        scores = getattr(sample, "probe_scores", {}) or {}
        if "base" not in scores or "teacher" not in scores:
            raise ValueError(f"sample {sample.index} lacks base/teacher probe scores")
        base_logs = scores["base"]["chosen_log_probs"]
        teacher_logs = scores["teacher"]["chosen_log_probs"]
        response_tokens = [int(value) for value in sample.tokens[-length:]]
        if not (len(response_tokens) == len(base_logs) == len(teacher_logs)):
            raise ValueError(
                f"sample {sample.index} length mismatch: "
                f"tokens={len(response_tokens)}, base={len(base_logs)}, teacher={len(teacher_logs)}"
            )

        current: list[dict[str, Any]] = []
        for position, (token_id, base_log, teacher_log) in enumerate(
            zip(response_tokens, base_logs, teacher_logs, strict=True)
        ):
            if token_id in special_ids:
                continue
            relative_position = (position + 0.5) / length
            if relative_position > args.max_relative_position:
                continue
            base_log = float(base_log)
            teacher_log = float(teacher_log)
            if not (math.isfinite(base_log) and math.isfinite(teacher_log)):
                continue
            p_base = math.exp(min(0.0, base_log))
            p_teacher = math.exp(min(0.0, teacher_log))
            vanilla = abs(teacher_log - base_log) * (1.0 - p_base)
            bernoulli = p_base - p_teacher
            if not (
                p_base >= args.min_base_prob
                and p_teacher <= args.max_teacher_prob
                and vanilla <= args.max_vanilla_suppression
                and bernoulli >= args.min_bernoulli_suppression
            ):
                continue
            left = max(0, position - args.context_tokens)
            right = min(length, position + args.context_tokens + 1)
            ratio = bernoulli / max(vanilla, 1e-12)
            # Favor a large Bernoulli-vs-Vanilla contrast and earlier branch points.
            rank_score = math.log10(1.0 + ratio) * bernoulli * (1.1 - relative_position)
            current.append(
                {
                    "sample_index": int(sample.index),
                    "sample_ordinal": ordinal,
                    "position": position,
                    "relative_position": relative_position,
                    "token_id": token_id,
                    "token": tokenizer.decode([token_id], skip_special_tokens=False).replace("\n", "\\n"),
                    "p_base": p_base,
                    "p_teacher": p_teacher,
                    "vanilla_suppression": vanilla,
                    "bernoulli_suppression": bernoulli,
                    "bernoulli_over_vanilla": ratio,
                    "rank_score": rank_score,
                    "label": str(sample.label),
                    "question": clean_prompt(sample.prompt),
                    "context": tokenizer.decode(
                        response_tokens[left:right], skip_special_tokens=False
                    ).replace("\n", "\\n"),
                }
            )
        if current:
            samples_with_candidates += 1
            current.sort(key=lambda row: row["rank_score"], reverse=True)
            all_rows.extend(current[: args.per_sample])

    all_rows.sort(key=lambda row: row["rank_score"], reverse=True)
    rows = all_rows[: args.global_limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "token_shortlist.csv", rows)
    (args.output_dir / "token_shortlist.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "source": str(args.source),
        "num_samples": len(samples),
        "wrong_complete_samples": wrong_complete,
        "wrong_complete_samples_with_candidates": samples_with_candidates,
        "shortlisted_tokens": len(rows),
        "thresholds": {
            "min_base_prob": args.min_base_prob,
            "max_teacher_prob": args.max_teacher_prob,
            "max_vanilla_suppression": args.max_vanilla_suppression,
            "min_bernoulli_suppression": args.min_bernoulli_suppression,
            "max_relative_position": args.max_relative_position,
        },
        "definitions": {
            "vanilla_suppression": "abs(log(pTeacher)-log(pBase))*(1-pBase)",
            "bernoulli_suppression": "pBase-pTeacher",
            "semantic_error_verified": False,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown = [
        "# DeepSeek Base error-token shortlist",
        "",
        "This is a statistical shortlist only. Mathematical error status still requires context review.",
        "",
        f"- Complete wrong Base trajectories: {wrong_complete}",
        f"- Trajectories with qualifying tokens: {samples_with_candidates}",
        f"- Exported token candidates: {len(rows)}",
        "",
        "| rank | sample | pos | token | pBase | pTeacher | Vanilla | Bernoulli | ratio | context |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(rows[:100], 1):
        context = str(row["context"]).replace("|", "\\|")
        if len(context) > 280:
            context = context[:277] + "..."
        markdown.append(
            f"| {rank} | {row['sample_index']} | {row['position']} | `{row['token']}` | "
            f"{row['p_base']:.6f} | {row['p_teacher']:.6f} | "
            f"{row['vanilla_suppression']:.6g} | {row['bernoulli_suppression']:.6f} | "
            f"{row['bernoulli_over_vanilla']:.1f}x | {context} |"
        )
    (args.output_dir / "SHORTLIST.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
