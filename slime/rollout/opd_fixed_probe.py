"""Fixed-trajectory diagnostics for OPD checkpoints.

The normal evaluation rollout is preserved.  After generation, this module
asks both the current student endpoint and the distillation teacher to score
the exact generated token sequence.  It can additionally rescore a saved
step-39 rollout so that several checkpoints are compared on identical tokens.

This module is intended to run on a compute node through ``--eval-function-path``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch

from slime.rollout import sglang_rollout
from slime.utils.async_utils import run
from slime.utils.http_utils import post
from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample

logger = logging.getLogger(__name__)


def _all_samples(data: dict[str, dict[str, Any]]) -> list[Any]:
    return [sample for info in data.values() for sample in info["samples"]]


def _load_samples(path: str) -> list[Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "samples" in payload:
        payload = payload["samples"]
    if isinstance(payload, list):
        return [Sample.from_dict(sample) if isinstance(sample, dict) else sample for sample in payload]
    raise TypeError(f"Unsupported fixed-probe payload in {path}: {type(payload)!r}")


def _pair_logprob_and_token(value: Any) -> tuple[float, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"Unexpected logprob entry: {value!r}")
    return float(value[0]), int(value[1])


def _eos_logprob(entries: Any, eos_ids: set[int]) -> float:
    if entries is None:
        return float("nan")
    if isinstance(entries, tuple):
        entries = list(entries)
    if isinstance(entries, list) and entries and not isinstance(entries[0], (list, tuple)):
        entries = [entries]

    values: list[float] = []
    for entry in entries or []:
        logprob, token_id = _pair_logprob_and_token(entry)
        if token_id in eos_ids:
            values.append(logprob)
    if not values:
        return float("nan")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _parse_top_logprobs(entries: Any) -> list[list[tuple[float, int]]]:
    """Normalize SGLang top-logprob rows while discarding decoded strings."""
    rows: list[list[tuple[float, int]]] = []
    for row in entries or []:
        rows.append([_pair_logprob_and_token(entry) for entry in row or []])
    return rows


def _parse_scores(response: dict[str, Any], sample: Any, eos_ids: set[int]) -> dict[str, Any]:
    meta = response.get("meta_info", {})
    chosen_entries = meta.get("input_token_logprobs")
    eos_entries = meta.get("input_token_ids_logprobs")
    response_length = int(sample.response_length)
    if response_length == 0:
        return {"chosen_log_probs": [], "eos_log_probs": [], "eos_token_ids": sorted(eos_ids)}
    if not chosen_entries or len(chosen_entries) < response_length:
        raise ValueError(
            f"Only {len(chosen_entries or [])} input logprobs for response_length={response_length}"
        )
    if not eos_entries or len(eos_entries) < response_length:
        raise ValueError(f"Only {len(eos_entries or [])} EOS entries for response_length={response_length}")

    chosen_entries = chosen_entries[-response_length:]
    eos_entries = eos_entries[-response_length:]
    chosen_log_probs: list[float] = []
    scored_token_ids: list[int] = []
    for entry in chosen_entries:
        logprob, token_id = _pair_logprob_and_token(entry)
        chosen_log_probs.append(logprob)
        scored_token_ids.append(token_id)

    expected = [int(token_id) for token_id in sample.tokens[-response_length:]]
    if scored_token_ids != expected:
        mismatch = next(
            (index for index, (actual, wanted) in enumerate(zip(scored_token_ids, expected)) if actual != wanted),
            None,
        )
        raise ValueError(f"Scored-token alignment failed at response offset {mismatch}")

    result = {
        "chosen_log_probs": chosen_log_probs,
        "eos_log_probs": [_eos_logprob(entries, eos_ids) for entries in eos_entries],
        "eos_token_ids": sorted(eos_ids),
    }
    top_entries = meta.get("input_top_logprobs")
    if top_entries:
        if len(top_entries) < response_length:
            raise ValueError(
                f"Only {len(top_entries)} input top-logprob rows for response_length={response_length}"
            )
        result["top_log_probs"] = _parse_top_logprobs(top_entries[-response_length:])
    return result


async def _score_one(
    endpoint: str,
    sample: Any,
    eos_ids: set[int],
    semaphore: asyncio.Semaphore,
    topk: int,
) -> dict[str, Any]:
    async with semaphore:
        payload = {
            "input_ids": list(sample.tokens),
            "sampling_params": {
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "logprob_start_len": 0,
            "token_ids_logprob": sorted(eos_ids),
        }
        if topk > 0:
            payload["top_logprobs_num"] = topk
        response = await post(
            endpoint,
            payload,
            max_retries=12,
        )
    return _parse_scores(response, sample, eos_ids)


async def _score_samples(
    samples: list[Any],
    endpoints: dict[str, str],
    eos_ids: set[int],
    concurrency: int,
    topk: int,
) -> None:
    semaphore = asyncio.Semaphore(concurrency)

    async def score_sample(index: int, sample: Any) -> None:
        scores = dict(getattr(sample, "probe_scores", {}) or {})
        for label, endpoint in endpoints.items():
            if label in scores:
                continue
            scores[label] = await _score_one(endpoint, sample, eos_ids, semaphore, topk)
        sample.probe_scores = scores
        if (index + 1) % 20 == 0 or index + 1 == len(samples):
            logger.info("Fixed probe scored %d/%d samples", index + 1, len(samples))

    await asyncio.gather(*(score_sample(index, sample) for index, sample in enumerate(samples)))


def _eos_ids(tokenizer: Any) -> set[int]:
    values = tokenizer.eos_token_id
    if isinstance(values, int):
        eos_ids = {values}
    else:
        eos_ids = {int(value) for value in values or []}
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
            eos_ids.add(token_id)
    if not eos_ids:
        raise ValueError("Could not determine an EOS token ID for fixed probe")
    return eos_ids


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    """Generate the ordinary eval rollout and attach fixed-probe scores."""

    output = sglang_rollout.generate_rollout(args, rollout_id, data_source, evaluation=evaluation)
    if not evaluation:
        return output

    label = os.environ.get("OPD_FIXED_PROBE_TARGET")
    if not label:
        raise ValueError("OPD_FIXED_PROBE_TARGET must name the student checkpoint")
    concurrency = int(os.environ.get("OPD_FIXED_PROBE_CONCURRENCY", "4"))
    topk = int(os.environ.get("OPD_FIXED_PROBE_TOPK", "0"))
    if topk < 0:
        raise ValueError("OPD_FIXED_PROBE_TOPK must be non-negative")
    teacher_url = args.rm_url.rstrip("/")
    if not teacher_url.endswith("/generate"):
        teacher_url += "/generate"
    student_url = sglang_rollout.get_model_url(args, "default", "/generate")
    tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    eos_ids = _eos_ids(tokenizer)

    samples = _all_samples(output.data)
    logger.info(
        "Fixed probe scoring %d generated samples as %s (EOS IDs %s)",
        len(samples),
        label,
        sorted(eos_ids),
    )
    run(
        _score_samples(
            samples,
            {label: student_url, "teacher": teacher_url},
            eos_ids,
            concurrency,
            topk,
        )
    )

    source_dump = os.environ.get("OPD_FIXED_PROBE_SOURCE_DUMP")
    score_output = os.environ.get("OPD_FIXED_PROBE_SCORE_OUTPUT")
    if source_dump:
        if not score_output:
            raise ValueError("OPD_FIXED_PROBE_SCORE_OUTPUT is required when rescoring a source dump")
        fixed_samples = _load_samples(source_dump)
        logger.info("Rescoring %d fixed samples from %s as %s", len(fixed_samples), source_dump, label)
        fixed_endpoints = {label: student_url}
        if os.environ.get("OPD_FIXED_PROBE_RESCORE_TEACHER", "1") == "1":
            fixed_endpoints["teacher"] = teacher_url
        run(_score_samples(fixed_samples, fixed_endpoints, eos_ids, concurrency, topk))
        destination = Path(score_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source_dump": source_dump,
                "target": label,
                "samples": fixed_samples,
            },
            destination,
        )
        logger.info("Saved fixed-trajectory scores to %s", destination)

    return output
