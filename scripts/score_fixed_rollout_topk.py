#!/usr/bin/env python3
"""Collect Top-K next-token sets on fixed saved rollout prefixes.

Unlike the broader policy-closeness scorer, this script does not rescore every
chosen response token.  It only records Top-K vocabulary IDs at uniformly
spaced response positions, which is the sole input needed by the fixed-Base
Top-K overlap analysis.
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
        except Exception as error:  # transient server/prefill failures are retryable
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
        request = {
            "input_ids": request_tokens,
            "sampling_params": {"max_new_tokens": 0, "skip_special_tokens": False},
            "return_logprob": True,
            "top_logprobs_num": top_k,
            "logprob_start_len": prompt_length + start - 1,
        }
        response = await post_with_retries(client, endpoint, request, max_retries)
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
            token_ids = [parse_entry(entry)[1] for entry in row or []]
            if len(token_ids) < top_k:
                raise ValueError(
                    f"Sample {sample.index}: only {len(token_ids)} Top-K entries "
                    f"at response offset {start + offset}"
                )
            output[start + offset] = token_ids
    return output


def load_existing(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    expected = {
        "model_label": args.model_label,
        "model_path": str(args.model_path),
        "source_dump": str(args.source_dump),
        "top_k": args.top_k,
        "top_k_positions": args.top_k_positions,
        "top_k_blocks": args.top_k_blocks,
    }
    if not path.exists():
        return {**expected, "records": {}}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        raise TypeError(f"Invalid resume payload: {path}")
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"Resume metadata mismatch for {key}: {payload.get(key)!r} != {value!r}"
            )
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
        newly_scored = 0
        for ordinal, sample in enumerate(samples):
            key = sample_key(sample)
            if key in records:
                continue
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
                "topk_token_ids": topk,
            }
            newly_scored += 1
            print(
                f"{args.model_label}: scored {ordinal + 1}/{len(samples)} "
                f"(response_length={sample.response_length}, topk_positions={len(topk)})",
                flush=True,
            )
            if newly_scored % args.save_every == 0:
                atomic_save(args.output, payload)


def main() -> None:
    args = parse_args()
    if args.top_k <= 0 or args.top_k_positions <= 0 or args.top_k_blocks <= 0:
        raise ValueError("Top-K settings must all be positive")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    samples = load_samples(args.source_dump)
    payload = load_existing(args.output, args)
    payload["num_samples"] = len(samples)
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
