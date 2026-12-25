#!/usr/bin/env python3
"""Generate resumable MBPP+ samples from an SGLang /generate endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def record_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["task_id"]), int(row["sample_id"])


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
    existing = load_jsonl(args.output) if args.output.exists() else []
    records = {record_key(row): row for row in existing}
    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    completed_since_save = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(None), trust_env=False) as client:
        async def generate(row: dict[str, Any], sample_id: int) -> None:
            nonlocal completed_since_save
            task_id = str(row["metadata"]["task_id"])
            key = (task_id, sample_id)
            if key in records:
                return
            payload = {
                "text": row["prompt"],
                "sampling_params": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "max_new_tokens": args.max_new_tokens,
                    "stop": ["\n```\n"],
                    "skip_special_tokens": False,
                    "no_stop_trim": True,
                    "spaces_between_special_tokens": False,
                    "sampling_seed": args.seed + sample_id,
                },
            }
            async with semaphore:
                result = await post_with_retries(client, args.endpoint, payload, args.max_retries)
            record = {
                "task_id": task_id,
                "sample_id": sample_id,
                "response": result["text"],
                "status": "completed",
            }
            async with lock:
                records[key] = record
                completed_since_save += 1
                if completed_since_save >= args.save_every:
                    atomic_save(args.output, sorted(records.values(), key=record_key))
                    completed_since_save = 0
                    print(f"Saved {len(records)}/{len(dataset) * args.samples_per_task}", flush=True)

        tasks = [
            asyncio.create_task(generate(row, sample_id))
            for row in dataset
            for sample_id in range(args.samples_per_task)
        ]
        await asyncio.gather(*tasks)

    atomic_save(args.output, sorted(records.values(), key=record_key))
    expected = len(dataset) * args.samples_per_task
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} samples, found {len(records)}")
    print(f"Generation complete: {len(records)} samples -> {args.output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=32)
    parser.add_argument("--max-retries", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
