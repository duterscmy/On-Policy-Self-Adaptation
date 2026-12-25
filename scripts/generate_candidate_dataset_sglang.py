#!/usr/bin/env python3
"""Generate and grade repeated SGLang rollouts for a small JSONL dataset."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_verl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=24)
    return parser.parse_args()


def write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def normalize_token_ids(value: Any) -> list[int]:
    """Normalize tokenizer outputs to one flat token-id sequence."""
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"expected one encoded prompt, got batch size {len(value)}")
        value = value[0]
    return [int(token) for token in value]


def encode_prompt(tokenizer: Any, prompt: Any) -> list[int]:
    """Encode either an already-rendered chat string or a message list.

    Candidate datasets exported from saved Slime rollouts contain the exact
    rendered prompt, including the assistant generation prefix. Reapplying a
    chat template to those strings duplicates the template and, with recent
    Transformers versions, may return a BatchEncoding rather than token IDs.
    """
    if isinstance(prompt, str):
        return normalize_token_ids(tokenizer.encode(prompt, add_special_tokens=False))
    if isinstance(prompt, list):
        return normalize_token_ids(
            tokenizer.apply_chat_template(
                prompt,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    raise TypeError(f"unsupported prompt type: {type(prompt)!r}")


async def post_with_retries(
    client: httpx.AsyncClient,
    endpoint: str,
    request: dict[str, Any],
    max_retries: int = 5,
) -> dict[str, Any]:
    error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=request)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("text"), str):
                raise TypeError(f"unexpected SGLang response: {result!r}")
            return result
        except Exception as caught:
            error = caught
            if attempt < max_retries:
                await asyncio.sleep(min(30, 2 * attempt))
    assert error is not None
    raise error


async def run(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    prompts: list[dict[str, Any]] = []
    for prompt_index, row in enumerate(rows):
        input_ids = encode_prompt(tokenizer, row["prompt"])
        prompts.append(
            {
                "prompt_index": prompt_index,
                "prompt": row["prompt"],
                "label": row["label"],
                "case_metadata": row.get("case_metadata", {}),
                "input_ids": input_ids,
                "outputs": [],
            }
        )

    payload: dict[str, Any] = {
        "model_label": args.model_label,
        "model_path": str(args.model_path),
        "sampling": {
            "samples_per_prompt": args.samples_per_prompt,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
        },
        "prompts": prompts,
    }
    semaphore = asyncio.Semaphore(args.concurrency)
    completed = 0
    lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=httpx.Timeout(None), trust_env=False) as client:

        async def generate(prompt_index: int, repeat_index: int) -> None:
            nonlocal completed
            prompt = prompts[prompt_index]
            sample_seed = args.seed + prompt_index * args.samples_per_prompt + repeat_index
            request = {
                "input_ids": prompt["input_ids"],
                "sampling_params": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "max_new_tokens": args.max_new_tokens,
                    "skip_special_tokens": False,
                    "no_stop_trim": True,
                    "spaces_between_special_tokens": False,
                    "sampling_seed": sample_seed,
                },
            }
            async with semaphore:
                result = await post_with_retries(client, args.endpoint, request)
            response = result["text"]
            meta = result.get("meta_info") or {}
            output = {
                "repeat_index": repeat_index,
                "seed": sample_seed,
                "response_text": response,
                "extracted_answer": extract_answer(response),
                "reward_value": float(grade_answer_verl(response, prompt["label"])),
                "finish_reason": meta.get("finish_reason"),
                "response_length": meta.get("completion_tokens"),
                "truncated": meta.get("finish_reason") == "length",
            }
            async with lock:
                prompt["outputs"].append(output)
                prompt["outputs"].sort(key=lambda item: item["repeat_index"])
                completed += 1
                if completed % 8 == 0:
                    write_atomic(args.output, payload)
                print(f"completed={completed}/{len(prompts) * args.samples_per_prompt}", flush=True)

        await asyncio.gather(
            *(
                generate(prompt_index, repeat_index)
                for prompt_index in range(len(prompts))
                for repeat_index in range(args.samples_per_prompt)
            )
        )

    for prompt in prompts:
        prompt.pop("input_ids", None)
    write_atomic(args.output, payload)
    return payload


def main() -> None:
    args = parse_args()
    payload = asyncio.run(run(args))
    total = sum(len(prompt["outputs"]) for prompt in payload["prompts"])
    correct = sum(
        output["reward_value"] > 0
        for prompt in payload["prompts"]
        for output in prompt["outputs"]
    )
    print(json.dumps({"total": total, "correct": correct}, indent=2), flush=True)


if __name__ == "__main__":
    main()
