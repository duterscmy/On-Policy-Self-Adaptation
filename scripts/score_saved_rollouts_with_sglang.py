#!/usr/bin/env python3
"""Attach one model's chosen-token log probabilities to a saved eval dump.

The scorer sends the exact saved token IDs to an already-running SGLang
server.  It never regenerates responses.  The output is checkpointed so a
preempted Slurm job can continue without rescoring completed samples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=8)
    return parser.parse_args()


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise TypeError(f"Unsupported sample payload in {path}: {type(values)!r}")
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def sample_key(sample: Sample) -> tuple[int | None, tuple[int, ...]]:
    return sample.index, tuple(int(token) for token in sample.tokens)


def load_or_initialize(source: list[Sample], output: Path, label: str) -> list[Sample]:
    if not output.exists():
        return source
    resumed = load_samples(output)
    source_keys = [sample_key(sample) for sample in source]
    resumed_keys = [sample_key(sample) for sample in resumed]
    if source_keys != resumed_keys:
        raise ValueError(f"Resume file {output} does not contain the same fixed trajectories")
    completed = sum(label in (getattr(sample, "probe_scores", {}) or {}) for sample in resumed)
    print(f"Resuming {output}: {completed}/{len(resumed)} samples already scored", flush=True)
    return resumed


def atomic_save(
    path: Path,
    samples: list[Sample],
    *,
    source_dump: Path,
    label: str,
    model: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    completed = sum(label in (getattr(sample, "probe_scores", {}) or {}) for sample in samples)
    torch.save(
        {
            "source_dump": str(source_dump),
            "teacher_label": label,
            "teacher_model": str(model),
            "completed_samples": completed,
            "samples": samples,
        },
        temporary,
    )
    temporary.replace(path)


def parse_logprob_entry(value: Any) -> tuple[float, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"Unexpected SGLang logprob entry: {value!r}")
    return float(value[0]), int(value[1])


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
            value = response.json()
            if not isinstance(value, dict):
                raise TypeError(f"SGLang returned {type(value)!r}, expected dict")
            return value
        except Exception as current_error:  # server prefill failures are often transient
            error = current_error
            print(f"request attempt {attempt}/{max_retries} failed: {current_error}", flush=True)
            if attempt < max_retries:
                await asyncio.sleep(min(30, 2 * attempt))
    assert error is not None
    raise error


async def score_sample(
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
    if prompt_length < 1:
        raise ValueError(f"Sample {sample.index} has invalid prompt length {prompt_length}")
    # Starting one token before the response retains the context needed to
    # score its first token while avoiding a large prompt-logprob response.
    payload = {
        "input_ids": tokens,
        "sampling_params": {"max_new_tokens": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": prompt_length - 1,
    }
    response = await post_with_retries(client, endpoint, payload, max_retries)
    entries = response.get("meta_info", {}).get("input_token_logprobs")
    if not entries or len(entries) < response_length:
        raise ValueError(
            f"Sample {sample.index}: received {len(entries or [])} input logprobs "
            f"for response_length={response_length}"
        )
    scored = [parse_logprob_entry(entry) for entry in entries[-response_length:]]
    expected_ids = tokens[-response_length:]
    actual_ids = [token_id for _, token_id in scored]
    if actual_ids != expected_ids:
        mismatch = next(
            (index for index, pair in enumerate(zip(actual_ids, expected_ids, strict=True)) if pair[0] != pair[1]),
            None,
        )
        raise ValueError(f"Sample {sample.index}: scored-token mismatch at response offset {mismatch}")
    return [logprob for logprob, _ in scored]


async def run(args: argparse.Namespace, samples: list[Sample]) -> None:
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits, trust_env=False) as client:
        newly_scored = 0
        for position, sample in enumerate(samples, start=1):
            scores = dict(getattr(sample, "probe_scores", {}) or {})
            if args.label in scores:
                continue
            chosen_log_probs = await score_sample(client, args.endpoint, sample, args.max_retries)
            scores[args.label] = {
                "chosen_log_probs": chosen_log_probs,
                "model": str(args.model),
                "fixed_token_scoring": True,
            }
            sample.probe_scores = scores
            newly_scored += 1
            print(
                f"{args.label}: scored {position}/{len(samples)} "
                f"(response_length={sample.response_length})",
                flush=True,
            )
            if newly_scored % args.save_every == 0:
                atomic_save(
                    args.output,
                    samples,
                    source_dump=args.source_dump,
                    label=args.label,
                    model=args.model,
                )


def main() -> None:
    args = parse_args()
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    source = load_samples(args.source_dump)
    samples = load_or_initialize(source, args.output, args.label)
    try:
        asyncio.run(run(args, samples))
    finally:
        # Preserve progress even when the server or allocation is interrupted.
        atomic_save(
            args.output,
            samples,
            source_dump=args.source_dump,
            label=args.label,
            model=args.model,
        )
    completed = sum(args.label in (getattr(sample, "probe_scores", {}) or {}) for sample in samples)
    if completed != len(samples):
        raise RuntimeError(f"Only {completed}/{len(samples)} samples were scored")
    manifest = {
        "source_dump": str(args.source_dump),
        "output": str(args.output),
        "teacher_label": args.label,
        "teacher_model": str(args.model),
        "num_samples": len(samples),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
