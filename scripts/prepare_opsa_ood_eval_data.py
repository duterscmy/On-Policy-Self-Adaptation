#!/usr/bin/env python3
"""Download and normalize the OPSA out-of-distribution math eval sets.

This script is intended to run on an Arrhenius compute node in the
``opsa-slime`` environment.  It pins each Hugging Face dataset to the HEAD
revision observed at download time and writes Slime-compatible JSONL files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi


DATASETS = {
    "aime-2025": {
        "repo_id": "zhuzilin/aime-2025",
        "output": "aime-2025/aime-2025.jsonl",
        "expected_rows": 30,
    },
    "hmmt-feb-2025": {
        "repo_id": "MathArena/hmmt_feb_2025",
        "output": "hmmt-feb-2025/hmmt-feb-2025.jsonl",
        "expected_rows": 30,
    },
    "math-500": {
        "repo_id": "HuggingFaceH4/MATH-500",
        "split": "test",
        "output": "math-500/math-500.jsonl",
        "expected_rows": 500,
    },
    "amc-2023": {
        "repo_id": "math-ai/amc23",
        "split": "test",
        "output": "amc-2023/amc-2023.jsonl",
        "expected_rows": 40,
    },
}


def _first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    raise KeyError(f"none of the expected keys {keys!r} are present; got {sorted(row)}")


def _normalize_prompt(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, list) and value:
        normalized = []
        for message in value:
            if not isinstance(message, dict) or "role" not in message or "content" not in message:
                raise TypeError(f"invalid chat message: {message!r}")
            normalized.append({"role": str(message["role"]), "content": str(message["content"])})
        return normalized
    raise TypeError(f"unsupported prompt value: {value!r}")


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    prompt = _first(row, "prompt", "problem", "question")
    label = _first(row, "label", "answer", "solution")
    return {"prompt": _normalize_prompt(prompt), "label": str(label)}


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/data"),
    )
    args = parser.parse_args()

    api = HfApi()
    for name, spec in DATASETS.items():
        repo_id = spec["repo_id"]
        split = spec.get("split", "train")
        revision = api.dataset_info(repo_id=repo_id).sha
        dataset = load_dataset(repo_id, split=split, revision=revision)
        rows = [_normalize_row(dict(row)) for row in dataset]
        expected_rows = spec["expected_rows"]
        if len(rows) != expected_rows:
            raise RuntimeError(f"{name}: expected {expected_rows} rows, found {len(rows)}")

        output = args.data_root / spec["output"]
        _atomic_write_jsonl(output, rows)
        _atomic_write_json(
            output.parent / "source.json",
            {
                "dataset": repo_id,
                "revision": revision,
                "split": split,
                "rows": len(rows),
                "output": output.name,
            },
        )
        print(f"{name}: {len(rows)} rows -> {output} (revision {revision})", flush=True)


if __name__ == "__main__":
    main()
