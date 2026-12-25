#!/usr/bin/env python3
"""Generate resumable, math-scored samples from an SGLang /generate endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

from slime.rollout.rm_hub.math_utils import grade_answer_verl


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def record_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["problem_index"]), int(row["sample_id"])


def atomic_save(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


async def post_with_retries(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, Any],
    max_retries: int,
) -> dict[str, Any]:
    error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=payload)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("text"), str):
                raise TypeError(f"Unexpected SGLang response: {result!r}")
            return result
        except Exception as caught:
            error = caught
            if attempt < max_retries:
                await asyncio.sleep(min(30, 2 * attempt))
    assert error is not None
    raise error


async def run(args: argparse.Namespace) -> None:
    dataset = load_jsonl(args.data)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=True,
    )
    prompts = [
        tokenizer.apply_chat_template(
            row[args.prompt_key],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for row in dataset
    ]
    existing = load_jsonl(args.output) if args.output.exists() else []
    records = {record_key(row): row for row in existing}
    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    completed_since_save = 0
    expected = len(dataset) * args.samples_per_problem

    async with httpx.AsyncClient(timeout=httpx.Timeout(None), trust_env=False) as client:

        async def generate(problem_index: int, row: dict[str, Any], sample_id: int) -> None:
            nonlocal completed_since_save
            key = (problem_index, sample_id)
            if key in records:
                return
            payload = {
                "text": prompts[problem_index],
                "sampling_params": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "max_new_tokens": args.max_new_tokens,
                    "skip_special_tokens": False,
                    "no_stop_trim": True,
                    "spaces_between_special_tokens": False,
                    "sampling_seed": args.seed + problem_index * args.samples_per_problem + sample_id,
                },
            }
            async with semaphore:
                result = await post_with_retries(client, args.endpoint, payload, args.max_retries)
            response = result["text"]
            label = row[args.label_key]
            record = {
                "problem_index": problem_index,
                "sample_id": sample_id,
                "index": problem_index * args.samples_per_problem + sample_id,
                "prompt": row[args.prompt_key],
                "rendered_prompt": prompts[problem_index],
                "label": label,
                "response": response,
                "reward": int(grade_answer_verl(response, label)),
                "status": "completed",
            }
            async with lock:
                records[key] = record
                completed_since_save += 1
                if completed_since_save >= args.save_every:
                    atomic_save(args.output, sorted(records.values(), key=record_key))
                    completed_since_save = 0
                    print(f"Saved {len(records)}/{expected}", flush=True)

        tasks = [
            asyncio.create_task(generate(problem_index, row, sample_id))
            for problem_index, row in enumerate(dataset)
            for sample_id in range(args.samples_per_problem)
        ]
        await asyncio.gather(*tasks)

    atomic_save(args.output, sorted(records.values(), key=record_key))
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} samples, found {len(records)}")
    print(f"Generation complete: {len(records)} samples -> {args.output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--samples-per-problem", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--max-retries", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
