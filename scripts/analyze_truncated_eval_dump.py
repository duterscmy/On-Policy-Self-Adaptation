#!/usr/bin/env python3
"""Summarize answer extractability and correctness for truncated eval samples."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_verl


ANSWER_LINE_RE = re.compile(r"(?i)Answer\s*:\s*([^\n]+)")


def ratio(count: int, total: int) -> float | None:
    return count / total if total else None


def summarize(samples: list[dict], *, truncated: bool | None, max_response_len: int) -> dict:
    selected = []
    for sample in samples:
        is_truncated = sample.get("status") == "truncated" or int(sample.get("response_length", 0)) >= max_response_len
        if truncated is None or is_truncated == truncated:
            selected.append(sample)

    rows = []
    for sample in selected:
        response = str(sample.get("response") or "")
        label = sample.get("label")
        extracted = extract_answer(response)
        answer_line = ANSWER_LINE_RE.findall(response)
        correct = bool(grade_answer_verl(response, label))
        rows.append(
            {
                "extractable_by_eval_rm": extracted is not None,
                "has_answer_line": bool(answer_line),
                "correct": correct,
            }
        )

    total = len(rows)
    extractable = sum(row["extractable_by_eval_rm"] for row in rows)
    answer_line = sum(row["has_answer_line"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "count": total,
        "extractable_by_eval_rm": extractable,
        "extractable_by_eval_rm_ratio": ratio(extractable, total),
        "unextractable_by_eval_rm": total - extractable,
        "unextractable_by_eval_rm_ratio": ratio(total - extractable, total),
        "has_answer_line": answer_line,
        "has_answer_line_ratio": ratio(answer_line, total),
        "correct": correct,
        "accuracy": ratio(correct, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--step", type=int, default=39)
    parser.add_argument("--max-response-len", type=int, default=32768)
    args = parser.parse_args()

    payload = torch.load(args.dump, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    summary = {
        "method": args.method,
        "step": args.step,
        "max_response_len": args.max_response_len,
        "sample_count": len(samples),
        "all": summarize(samples, truncated=None, max_response_len=args.max_response_len),
        "truncated": summarize(samples, truncated=True, max_response_len=args.max_response_len),
        "not_truncated": summarize(samples, truncated=False, max_response_len=args.max_response_len),
    }

    examples = []
    for sample in samples:
        response = str(sample.get("response") or "")
        is_truncated = sample.get("status") == "truncated" or int(sample.get("response_length", 0)) >= args.max_response_len
        extracted = extract_answer(response)
        if is_truncated and extracted is None and len(examples) < 10:
            examples.append(
                {
                    "index": sample.get("index"),
                    "group_index": sample.get("group_index"),
                    "label": sample.get("label"),
                    "response_length": sample.get("response_length"),
                    "status": sample.get("status"),
                    "response_tail": response[-1000:],
                }
            )
    summary["truncated_unextractable_examples"] = examples

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = [
        f"# {args.method} step {args.step}: truncated-answer analysis",
        "",
        "| subset | count | extractable | unextractable | correct |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (("all", "all"), ("truncated", "truncated"), ("not_truncated", "not truncated")):
        row = summary[key]
        lines.append(
            f"| {label} | {row['count']} | {row['extractable_by_eval_rm']} "
            f"({row['extractable_by_eval_rm_ratio'] or 0:.2%}) | {row['unextractable_by_eval_rm']} "
            f"({row['unextractable_by_eval_rm_ratio'] or 0:.2%}) | {row['correct']} "
            f"({row['accuracy'] or 0:.2%}) |"
        )
    args.output_md.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
