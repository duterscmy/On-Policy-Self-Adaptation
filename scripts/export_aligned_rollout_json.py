#!/usr/bin/env python3
"""Export aligned Slime rollout dumps to portable JSON files.

The source ``.pt`` files are PyTorch serialization containers and therefore
are not intended to be opened as text.  This utility groups samples by their
exact prompt, preserves the source order of repeated generations, and writes
separate text and token-id JSON files with identical nesting/order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from slime.utils.types import Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="NAME:PATH",
        help="model/method name and source rollout dump; repeat in output order",
    )
    parser.add_argument(
        "--reference",
        default="base",
        help="source whose prompt and within-prompt ordering defines canonical order",
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def split_source(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition(":")
    if not separator or not name or not path:
        raise ValueError(f"Invalid --source {value!r}; expected NAME:PATH")
    return name, Path(path)


def load_samples(path: Path) -> list[Sample]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    values = payload["samples"] if isinstance(payload, dict) else payload
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{path}: expected a list/tuple of samples, got {type(values).__name__}")
    return [Sample.from_dict(value) if isinstance(value, dict) else value for value in values]


def json_value(value: Any) -> Any:
    """Convert common rollout metadata values to JSON-native objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return str(value)


def canonical_prompt(prompt: Any) -> str:
    return json.dumps(json_value(prompt), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def user_content(prompt: Any) -> Any:
    """Extract the dataset question while ignoring model-specific assistant prefixes."""
    if isinstance(prompt, list):
        for message in reversed(prompt):
            if isinstance(message, dict) and str(message.get("role", "")).lower() == "user":
                return message.get("content", "")
        return prompt
    if isinstance(prompt, str):
        matches = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, flags=re.DOTALL)
        if matches:
            return matches[-1].strip()
        if "<|im_start|>assistant" in prompt:
            return prompt.split("<|im_start|>assistant", 1)[0].strip()
        return prompt.strip()
    return prompt


def prompt_hash(prompt_key: str) -> str:
    return hashlib.sha256(prompt_key.encode("utf-8")).hexdigest()[:24]


def reward_value(reward: Any) -> float | None:
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "accuracy", "acc", "math"):
            value = reward.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def response_tokens(sample: Sample) -> list[int]:
    length = int(sample.response_length)
    if length < 0 or length > len(sample.tokens):
        raise ValueError(
            f"sample index={sample.index}: invalid response_length={length} for {len(sample.tokens)} tokens"
        )
    return [int(token) for token in sample.tokens[-length:]] if length else []


def common_record(sample: Sample, source_ordinal: int, repeat_index: int) -> dict[str, Any]:
    status = str(getattr(sample.status, "value", sample.status))
    return {
        "repeat_index": repeat_index,
        "source_ordinal": source_ordinal,
        "sample_index": json_value(sample.index),
        "group_index": json_value(sample.group_index),
        "rollout_id": json_value(sample.rollout_id),
        "response_length": int(sample.response_length),
        "status": status,
        "truncated": status.lower() == "truncated",
        "label": json_value(sample.label),
        "reward": json_value(sample.reward),
        "reward_value": reward_value(sample.reward),
    }


def group_samples(
    samples: list[Sample], key_mode: str
) -> tuple[list[str], dict[str, list[tuple[int, Sample]]]]:
    order: list[str] = []
    grouped: dict[str, list[tuple[int, Sample]]] = defaultdict(list)
    for ordinal, sample in enumerate(samples):
        if key_mode == "prompt":
            key = canonical_prompt(sample.prompt)
        elif key_mode == "user_content":
            key = canonical_prompt(user_content(sample.prompt))
        elif key_mode == "group_index":
            if sample.group_index is None:
                raise ValueError(f"sample ordinal={ordinal} has no group_index")
            key = str(sample.group_index)
        else:
            raise ValueError(f"Unsupported grouping mode: {key_mode}")
        if key not in grouped:
            order.append(key)
        grouped[key].append((ordinal, sample))
    return order, grouped


def alignment_errors_for(
    names: list[str],
    reference: str,
    prompt_orders: dict[str, list[str]],
    grouped: dict[str, dict[str, list[tuple[int, Sample]]]],
) -> list[str]:
    reference_order = prompt_orders[reference]
    reference_keys = set(reference_order)
    errors: list[str] = []
    for name in names:
        keys = set(prompt_orders[name])
        missing = reference_keys - keys
        extra = keys - reference_keys
        if missing or extra:
            errors.append(f"{name}: missing_groups={len(missing)}, extra_groups={len(extra)}")
            continue
        for key in reference_order:
            expected = len(grouped[reference][key])
            actual = len(grouped[name][key])
            if actual != expected:
                errors.append(f"{name}: group={key!r} repeats={actual}, expected={expected}")
    return errors


def main() -> None:
    args = parse_args()
    parsed_sources = [split_source(value) for value in args.source]
    names = [name for name, _ in parsed_sources]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate source names: {names}")
    if args.reference not in names:
        raise ValueError(f"Reference {args.reference!r} is not among sources {names}")

    for _, path in parsed_sources:
        if not path.is_file():
            raise FileNotFoundError(path)

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=True,
    )
    special_ids = {int(token) for token in tokenizer.all_special_ids}

    loaded: dict[str, list[Sample]] = {name: load_samples(path) for name, path in parsed_sources}
    # Prefer exact prompt identity. Different models can append different
    # assistant prefixes (for example, an empty no-thinking block), so the
    # first fallback extracts the user message. group_index is a final fallback
    # when it is actually present. Every mode requires identical group sets and
    # repeat counts across all sources.
    grouped: dict[str, dict[str, list[tuple[int, Sample]]]] = {}
    prompt_orders: dict[str, list[str]] = {}
    alignment_key = ""
    alignment_errors: list[str] = []
    for candidate in ("prompt", "user_content", "group_index"):
        alignment_key = candidate
        grouped = {}
        prompt_orders = {}
        try:
            for name in names:
                prompt_orders[name], grouped[name] = group_samples(loaded[name], alignment_key)
        except ValueError:
            continue
        alignment_errors = alignment_errors_for(names, args.reference, prompt_orders, grouped)
        if not alignment_errors:
            break
    if alignment_errors:
        raise ValueError("Cannot align rollout dumps:\n" + "\n".join(alignment_errors[:100]))

    reference_order = prompt_orders[args.reference]

    text_prompts: list[dict[str, Any]] = []
    token_prompts: list[dict[str, Any]] = []
    repeat_counts: list[int] = []
    for prompt_order, key in enumerate(reference_order):
        reference_sample = grouped[args.reference][key][0][1]
        question = user_content(reference_sample.prompt)
        reference_prompt_key = canonical_prompt(question)
        prompt_info = {
            "prompt_order": prompt_order,
            "prompt_id": prompt_hash(reference_prompt_key),
            "alignment_group": key,
            "question": json_value(question),
            "prompt": json_value(reference_sample.prompt),
            "source_prompts": {
                name: json_value(grouped[name][key][0][1].prompt) for name in names
            },
            "label": json_value(reference_sample.label),
        }
        text_outputs: dict[str, list[dict[str, Any]]] = {}
        token_outputs: dict[str, list[dict[str, Any]]] = {}
        repeats = len(grouped[args.reference][key])
        repeat_counts.append(repeats)
        for name in names:
            text_outputs[name] = []
            token_outputs[name] = []
            for repeat_index, (ordinal, sample) in enumerate(grouped[name][key]):
                tokens = response_tokens(sample)
                filtered_tokens = [token for token in tokens if token not in special_ids]
                common = common_record(sample, ordinal, repeat_index)
                text_outputs[name].append(
                    {
                        **common,
                        "response_text": tokenizer.decode(tokens, skip_special_tokens=True),
                        "token_count_excluding_special": len(filtered_tokens),
                    }
                )
                token_outputs[name].append(
                    {
                        **common,
                        "response_token_ids": filtered_tokens,
                        "raw_response_token_ids": tokens,
                    }
                )
        text_prompts.append({**prompt_info, "outputs": text_outputs})
        token_prompts.append(
            {
                "prompt_order": prompt_order,
                "prompt_id": prompt_hash(reference_prompt_key),
                "alignment_group": key,
                "outputs": token_outputs,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_manifest = {
        name: {
            "path": str(path.resolve()),
            "num_samples": len(loaded[name]),
            "num_prompts": len(grouped[name]),
        }
        for name, path in parsed_sources
    }
    metadata = {
        "format_version": 1,
        "alignment_key": alignment_key,
        "alignment": (
            f"Grouped by {alignment_key}. Prompt order follows the reference source; "
            "repeat_index preserves each source's generation order within that prompt. "
            "Repeat indices align storage order, but stochastic draws have no semantic one-to-one pairing."
        ),
        "reference_source": args.reference,
        "source_order": names,
        "tokenizer": str(args.tokenizer.resolve()),
        "num_prompts": len(reference_order),
        "repeats_per_prompt": sorted(set(repeat_counts)),
        "sources": source_manifest,
    }
    text_payload = {"metadata": metadata, "prompts": text_prompts}
    token_payload = {"metadata": metadata, "prompts": token_prompts}

    text_path = args.output_dir / "aligned_on_policy_outputs_text.json"
    token_path = args.output_dir / "aligned_on_policy_outputs_token_ids.json"
    manifest_path = args.output_dir / "alignment_manifest.json"
    text_path.write_text(json.dumps(text_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    token_path.write_text(json.dumps(token_payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"text_json={text_path} bytes={text_path.stat().st_size}")
    print(f"token_json={token_path} bytes={token_path.stat().st_size}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
