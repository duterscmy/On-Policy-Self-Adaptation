#!/usr/bin/env python3
"""Render EvalPlus MBPP+ prompts with a model-family chat template."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


EXPECTED_TASKS = 378
MAGIC = "-[[]]-this-is-really-our-highest-priority-[[]]-"
INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
RESPONSE_PREFIX = (
    "Below is a Python script with a self-contained function that solves the "
    "problem and passes corresponding tests:"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def render_prompt(tokenizer: Any, task_prompt: str, prompt_style: str) -> str:
    user = f"{INSTRUCTION_PREFIX}\n```\n{task_prompt.strip()}\n```\n"
    if prompt_style == "deepseek_r1_thinking":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )

    assistant = f"{RESPONSE_PREFIX}\n```python\n{MAGIC}\n```\n"
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        tokenize=False,
        enable_thinking=False,
    )
    if rendered.count(MAGIC) != 1:
        raise RuntimeError("EvalPlus prompt sentinel was altered by the chat template")
    return rendered.split(MAGIC, 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--prompt-style",
        choices=("qwen3_non_thinking", "deepseek_r1_thinking"),
        default="qwen3_non_thinking",
    )
    args = parser.parse_args()

    manifest = load_jsonl(args.manifest)
    if len(manifest) != EXPECTED_TASKS:
        raise RuntimeError(f"Expected {EXPECTED_TASKS} tasks, found {len(manifest)}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    rows = [
        {
            "prompt": render_prompt(tokenizer, row["prompt"], args.prompt_style),
            "label": "0",
            "metadata": {
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
            },
        }
        for row in manifest
    ]
    atomic_write_jsonl(args.output, rows)
    print(f"Rendered {len(rows)} MBPP+ prompts -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
