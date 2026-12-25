#!/usr/bin/env python3
"""Print a small, JSON-safe alignment diagnostic for Slime rollout dumps."""

from __future__ import annotations

import argparse
import json
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slime.utils.types import Sample


def safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if torch.is_tensor(value):
        return {"type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, metavar="NAME:PATH")
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    result: dict[str, Any] = {}
    for value in args.source:
        name, separator, raw_path = value.partition(":")
        if not separator:
            raise ValueError(value)
        path = Path(raw_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        values = payload["samples"] if isinstance(payload, dict) else payload
        samples = [Sample.from_dict(item) if isinstance(item, dict) else item for item in values]
        records = []
        for ordinal, sample in enumerate(samples[: args.count]):
            records.append(
                {
                    "ordinal": ordinal,
                    "index": sample.index,
                    "group_index": sample.group_index,
                    "rollout_id": sample.rollout_id,
                    "prompt": safe(sample.prompt),
                    "label": safe(sample.label),
                    "metadata": safe(sample.metadata),
                    "apply_chat_template_kwargs": safe(sample.apply_chat_template_kwargs),
                }
            )
        result[name] = {"path": str(path), "num_samples": len(samples), "records": records}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
