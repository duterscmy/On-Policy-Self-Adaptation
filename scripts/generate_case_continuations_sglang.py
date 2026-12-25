#!/usr/bin/env python3
"""Generate free continuations from exact token prefixes of a saved Slime sample."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import torch
from transformers import AutoTokenizer

from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_verl
from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dump", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, required=True)
    parser.add_argument(
        "--cut",
        action="append",
        required=True,
        metavar="NAME:RESPONSE_POSITION",
        help="Generate after this many response tokens from the saved sample.",
    )
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--samples-per-cut", type=int, default=1)
    parser.add_argument("--stop-after-correct", action="store_true")
    return parser.parse_args()


def load_sample(path: Path, sample_index: int) -> Sample:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    samples = [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]
    matches = [sample for sample in samples if int(sample.index) == sample_index]
    if len(matches) != 1:
        raise ValueError(f"sample {sample_index}: expected one match in {path}, found {len(matches)}")
    return matches[0]


def parse_cut(specification: str) -> tuple[str, int]:
    name, position_text = specification.rsplit(":", 1)
    return name, int(position_text)


async def post_with_retries(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, Any],
    max_retries: int = 5,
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


async def run(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=True,
    )
    sample = load_sample(args.source_dump, args.sample_index)
    tokens = [int(token) for token in sample.tokens]
    response_length = int(sample.response_length)
    prompt_length = len(tokens) - response_length
    response_tokens = tokens[prompt_length:]
    cuts = [parse_cut(value) for value in args.cut]
    output: dict[str, Any] = {
        "model_label": args.model_label,
        "model_path": str(args.model_path),
        "source_dump": str(args.source_dump),
        "sample_index": sample.index,
        "label": sample.label,
        "saved_response_length": response_length,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "samples_per_cut": args.samples_per_cut,
            "stop_after_correct": args.stop_after_correct,
        },
        "cuts": {},
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), trust_env=False) as client:
        for cut_index, (name, response_position) in enumerate(cuts):
            if not 0 <= response_position <= response_length:
                raise ValueError(f"cut {name}: {response_position} is outside [0, {response_length}]")
            prefix_tokens = tokens[: prompt_length + response_position]
            prefix_response = tokenizer.decode(response_tokens[:response_position], skip_special_tokens=False)
            generations = []
            for sample_id in range(args.samples_per_cut):
                sample_seed = args.seed + cut_index * args.samples_per_cut + sample_id
                request = {
                    "input_ids": prefix_tokens,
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
                print(
                    f"generating {name} sample {sample_id} seed {sample_seed} "
                    f"after response token {response_position}",
                    flush=True,
                )
                result = await post_with_retries(client, args.endpoint, request)
                continuation = result["text"]
                combined_response = prefix_response + continuation
                meta = result.get("meta_info") or {}
                reward = int(grade_answer_verl(combined_response, sample.label))
                generations.append(
                    {
                        "sample_id": sample_id,
                        "seed": sample_seed,
                        "continuation": continuation,
                        "combined_response": combined_response,
                        "extracted_answer": extract_answer(combined_response),
                        "reward": reward,
                        "finish_reason": meta.get("finish_reason"),
                        "completion_tokens": meta.get("completion_tokens"),
                    }
                )
                if args.stop_after_correct and reward == 1:
                    print(f"correct continuation found for {name} at seed {sample_seed}", flush=True)
                    break
            output["cuts"][name] = {
                "response_position": response_position,
                "prefix_token_count": len(prefix_tokens),
                "prefix_response": prefix_response,
                "generations": generations,
            }
    return output


def main() -> None:
    args = parse_args()
    payload = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    summary = {
        "model_label": payload["model_label"],
        "sample_index": payload["sample_index"],
        "label": payload["label"],
        "cuts": {
            name: {
                "response_position": value["response_position"],
                "generations": [
                    {
                        "sample_id": generation["sample_id"],
                        "seed": generation["seed"],
                        "extracted_answer": generation["extracted_answer"],
                        "reward": generation["reward"],
                        "finish_reason": generation["finish_reason"],
                        "completion_tokens": generation["completion_tokens"],
                    }
                    for generation in value["generations"]
                ],
            }
            for name, value in payload["cuts"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
