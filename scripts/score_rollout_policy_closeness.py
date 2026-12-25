#!/usr/bin/env python3
"""Rescore saved rollouts for policy-closeness analysis.

The exact saved token sequences are scored by one SGLang model.  Chosen-token
log probabilities are collected for every response token.  Top-k vocabulary
sets are collected only in a few uniformly spaced blocks so that long CoT
responses do not produce multi-gigabyte HTTP responses.  Results are saved
atomically and can resume after Slurm preemption.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from array import array
from pathlib import Path
from typing import Any

import httpx
import torch

from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-k-positions", type=int, default=256)
    parser.add_argument("--top-k-blocks", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=8)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise TypeError(f"Unsupported sample payload in {path}: {type(values)!r}")
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def sample_key(sample: Sample) -> str:
    values = array("I", (int(token) for token in sample.tokens))
    digest = hashlib.sha256(values.tobytes()).hexdigest()[:24]
    return f"{sample.index}:{len(sample.tokens)}:{digest}"


def parse_entry(value: Any) -> tuple[float, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"Unexpected SGLang logprob entry: {value!r}")
    return float(value[0]), int(value[1])


async def post_with_retries(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, Any],
    max_retries: int,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=payload)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise TypeError(f"SGLang returned {type(result)!r}, expected dict")
            return result
        except Exception as error:  # transient prefill/server errors are retryable
            last_error = error
            print(f"request attempt {attempt}/{max_retries} failed: {error}", flush=True)
            if attempt < max_retries:
                await asyncio.sleep(min(30, 2 * attempt))
    assert last_error is not None
    raise last_error


def uniform_blocks(length: int, budget: int, count: int) -> list[tuple[int, int]]:
    if length <= 0 or budget <= 0 or count <= 0:
        return []
    if length <= budget:
        return [(0, length)]
    width = max(1, budget // count)
    width = min(width, length)
    maximum_start = length - width
    starts = [round(index * maximum_start / max(1, count - 1)) for index in range(count)]
    blocks: list[tuple[int, int]] = []
    for start in sorted(set(starts)):
        end = min(length, start + width)
        if blocks and start <= blocks[-1][1]:
            blocks[-1] = (blocks[-1][0], max(blocks[-1][1], end))
        else:
            blocks.append((start, end))
    return blocks


async def score_chosen_tokens(
    client: httpx.AsyncClient,
    endpoint: str,
    sample: Sample,
    max_retries: int,
) -> list[float]:
    response_length = int(sample.response_length)
    if response_length == 0:
        return []
    tokens = [int(token) for token in sample.tokens]
    prompt_length = len(tokens) - response_length
    payload = {
        "input_ids": tokens,
        "sampling_params": {"max_new_tokens": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": prompt_length - 1,
    }
    response = await post_with_retries(client, endpoint, payload, max_retries)
    entries = response.get("meta_info", {}).get("input_token_logprobs") or []
    if len(entries) < response_length:
        raise ValueError(
            f"Sample {sample.index}: {len(entries)} chosen-token rows for {response_length} tokens"
        )
    parsed = [parse_entry(entry) for entry in entries[-response_length:]]
    expected = tokens[-response_length:]
    actual = [token_id for _, token_id in parsed]
    if actual != expected:
        mismatch = next(
            index for index, pair in enumerate(zip(actual, expected, strict=True)) if pair[0] != pair[1]
        )
        raise ValueError(f"Sample {sample.index}: chosen-token mismatch at response offset {mismatch}")
    return [logprob for logprob, _ in parsed]


async def score_topk_blocks(
    client: httpx.AsyncClient,
    endpoint: str,
    sample: Sample,
    *,
    top_k: int,
    position_budget: int,
    block_count: int,
    max_retries: int,
) -> dict[int, list[int]]:
    response_length = int(sample.response_length)
    if response_length == 0 or top_k == 0:
        return {}
    tokens = [int(token) for token in sample.tokens]
    prompt_length = len(tokens) - response_length
    output: dict[int, list[int]] = {}
    for start, end in uniform_blocks(response_length, position_budget, block_count):
        width = end - start
        request_tokens = tokens[: prompt_length + end]
        payload = {
            "input_ids": request_tokens,
            "sampling_params": {"max_new_tokens": 0, "skip_special_tokens": False},
            "return_logprob": True,
            "top_logprobs_num": top_k,
            "logprob_start_len": prompt_length + start - 1,
        }
        response = await post_with_retries(client, endpoint, payload, max_retries)
        meta = response.get("meta_info", {})
        chosen_entries = meta.get("input_token_logprobs") or []
        top_entries = meta.get("input_top_logprobs") or []
        if len(chosen_entries) < width or len(top_entries) < width:
            raise ValueError(
                f"Sample {sample.index}: incomplete top-k block {start}:{end}; "
                f"chosen={len(chosen_entries)}, top={len(top_entries)}"
            )
        chosen = [parse_entry(entry) for entry in chosen_entries[-width:]]
        expected = tokens[prompt_length + start : prompt_length + end]
        actual = [token_id for _, token_id in chosen]
        if actual != expected:
            raise ValueError(f"Sample {sample.index}: top-k block token mismatch at {start}:{end}")
        for offset, row in enumerate(top_entries[-width:]):
            output[start + offset] = [parse_entry(entry)[1] for entry in row or []]
    return output


def load_existing(path: Path, expected_label: str, source_dump: Path) -> dict[str, Any]:
    if not path.exists():
        return {"model_label": expected_label, "source_dump": str(source_dump), "records": {}}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("model_label") != expected_label or payload.get("source_dump") != str(source_dump):
        raise ValueError(f"Resume metadata mismatch in {path}")
    if not isinstance(payload.get("records"), dict):
        raise TypeError(f"Invalid records in {path}")
    return payload


def atomic_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


async def run(args: argparse.Namespace, samples: list[Sample], payload: dict[str, Any]) -> None:
    records: dict[str, Any] = payload["records"]
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits, trust_env=False) as client:
        new_records = 0
        for ordinal, sample in enumerate(samples):
            key = sample_key(sample)
            if key in records:
                continue
            chosen = await score_chosen_tokens(client, args.endpoint, sample, args.max_retries)
            topk = await score_topk_blocks(
                client,
                args.endpoint,
                sample,
                top_k=args.top_k,
                position_budget=args.top_k_positions,
                block_count=args.top_k_blocks,
                max_retries=args.max_retries,
            )
            records[key] = {
                "ordinal": ordinal,
                "sample_index": sample.index,
                "response_length": int(sample.response_length),
                "chosen_log_probs": chosen,
                "topk_token_ids": topk,
            }
            new_records += 1
            print(
                f"{args.model_label}: scored {ordinal + 1}/{len(samples)} "
                f"(response_length={sample.response_length}, topk_positions={len(topk)})",
                flush=True,
            )
            if new_records % args.save_every == 0:
                atomic_save(args.output, payload)


def main() -> None:
    args = parse_args()
    if args.top_k < 0 or args.top_k_positions < 0 or args.top_k_blocks < 0:
        raise ValueError("Top-k settings must be non-negative")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    samples = load_samples(args.source_dump)
    payload = load_existing(args.output, args.model_label, args.source_dump)
    payload.update(
        {
            "model_label": args.model_label,
            "model_path": str(args.model_path),
            "source_dump": str(args.source_dump),
            "top_k": args.top_k,
            "top_k_positions": args.top_k_positions,
            "top_k_blocks": args.top_k_blocks,
            "num_samples": len(samples),
        }
    )
    print(f"Resuming {args.output}: {len(payload['records'])}/{len(samples)} complete", flush=True)
    try:
        asyncio.run(run(args, samples, payload))
    finally:
        atomic_save(args.output, payload)
    if len(payload["records"]) != len(samples):
        raise RuntimeError(f"Only {len(payload['records'])}/{len(samples)} samples were scored")
    manifest = {key: value for key, value in payload.items() if key != "records"}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
