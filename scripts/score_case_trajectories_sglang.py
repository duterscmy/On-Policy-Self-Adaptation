#!/usr/bin/env python3
"""Score a few saved case trajectories, including EOS probability at every prefix."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", action="append", required=True, metavar="NAME:DUMP:INDEX")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_sample(specification: str) -> tuple[str, Path, Sample]:
    name, path_text, index_text = specification.split(":", 2)
    path = Path(path_text)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    samples = [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]
    matches = [sample for sample in samples if int(sample.index) == int(index_text)]
    if len(matches) != 1:
        raise ValueError(f"{specification}: expected one sample, found {len(matches)}")
    return name, path, matches[0]


def pair(value: Any) -> tuple[float, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"Malformed log-probability entry: {value!r}")
    return float(value[0]), int(value[1])


def eos_logprob(entries: Any, eos_ids: set[int]) -> float:
    if isinstance(entries, list) and entries and not isinstance(entries[0], (list, tuple)):
        entries = [entries]
    values = [pair(entry)[0] for entry in entries or [] if pair(entry)[1] in eos_ids]
    if not values:
        return float("nan")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


async def score(
    client: httpx.AsyncClient,
    endpoint: str,
    sample: Sample,
    eos_ids: set[int],
) -> dict[str, Any]:
    length = int(sample.response_length)
    tokens = [int(token) for token in sample.tokens]
    prompt_length = len(tokens) - length
    request = {
        "input_ids": tokens,
        "sampling_params": {"max_new_tokens": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": prompt_length - 1,
        "token_ids_logprob": sorted(eos_ids),
    }
    response = await client.post(endpoint, json=request)
    response.raise_for_status()
    metadata = response.json().get("meta_info", {})
    chosen_entries = (metadata.get("input_token_logprobs") or [])[-length:]
    eos_entries = (metadata.get("input_token_ids_logprobs") or [])[-length:]
    if len(chosen_entries) != length or len(eos_entries) != length:
        raise ValueError(
            f"sample {sample.index}: expected {length} rows, got chosen={len(chosen_entries)}, eos={len(eos_entries)}"
        )
    chosen = [pair(entry) for entry in chosen_entries]
    expected = tokens[-length:]
    if [token for _, token in chosen] != expected:
        raise ValueError(f"sample {sample.index}: token alignment failed")
    return {
        "sample_index": sample.index,
        "response_length": length,
        "response_tokens": expected,
        "chosen_log_probs": [value for value, _ in chosen],
        "eos_log_probs": [eos_logprob(entries, eos_ids) for entries in eos_entries],
        "reward": sample.reward,
        "status": str(getattr(sample.status, "value", sample.status)),
        "prompt": sample.prompt,
        "label": sample.label,
        "response": sample.response,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    values = tokenizer.eos_token_id
    eos_ids = {int(values)} if isinstance(values, int) else {int(value) for value in values or []}
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
            eos_ids.add(token_id)
    trajectories = [load_sample(value) for value in args.trajectory]
    output: dict[str, Any] = {
        "model_label": args.model_label,
        "model_path": str(args.model_path),
        "eos_token_ids": sorted(eos_ids),
        "records": {},
    }
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits, trust_env=False) as client:
        for name, path, sample in trajectories:
            print(f"scoring {name}: sample {sample.index}, length {sample.response_length}", flush=True)
            record = await score(client, args.endpoint, sample, eos_ids)
            record["source_dump"] = str(path)
            output["records"][name] = record
    return output


def main() -> None:
    args = parse_args()
    payload = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.output)
    manifest = {
        "model_label": payload["model_label"],
        "model_path": payload["model_path"],
        "eos_token_ids": payload["eos_token_ids"],
        "trajectories": {
            key: {
                "sample_index": value["sample_index"],
                "response_length": value["response_length"],
                "source_dump": value["source_dump"],
            }
            for key, value in payload["records"].items()
        },
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
