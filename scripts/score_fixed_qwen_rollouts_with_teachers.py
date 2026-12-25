#!/usr/bin/env python3
"""Score one fixed Qwen3-1.7B rollout set with the formal 4B and 8B teachers."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch

from opd_probe.modeling import assert_same_tokenizer, load_model, load_tokenizer, score_generated_tokens
from slime.rollout.rm_hub.math_utils import grade_answer_verl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--student-tokenizer", type=Path, required=True)
    parser.add_argument("--teacher-4b", type=Path, required=True)
    parser.add_argument("--teacher-8b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--logit-chunk-size", type=int, default=128)
    return parser.parse_args()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prompt_ids(tokenizer, rollout: dict, enable_thinking: bool) -> torch.Tensor:
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "enable_thinking": enable_thinking,
    }
    try:
        ids = tokenizer.apply_chat_template(rollout["prompt_messages"], **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        ids = tokenizer.apply_chat_template(rollout["prompt_messages"], **kwargs)
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
    if not isinstance(ids, torch.Tensor):
        ids = torch.as_tensor(ids)
    if ids.ndim == 2:
        ids = ids[0]
    return ids.to(torch.long).cpu()


def score_teacher(
    *,
    teacher_path: Path,
    teacher_key: str,
    source_run: Path,
    output_dir: Path,
    student_tokenizer,
    enable_thinking: bool,
    logit_chunk_size: int,
) -> None:
    shard_dir = output_dir / f"scores_{teacher_key}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    teacher_tokenizer = load_tokenizer(str(teacher_path))
    assert_same_tokenizer(student_tokenizer, teacher_tokenizer)
    print(f"Tokenizer compatibility passed: {teacher_key}", flush=True)
    model = load_model(str(teacher_path), "bfloat16", "cuda", "sdpa")
    try:
        token_paths = sorted((source_run / "tokens").glob("*.parquet"))
        for index, token_path in enumerate(token_paths, start=1):
            destination = shard_dir / token_path.name
            if destination.exists():
                continue
            rollout_path = source_run / "rollouts" / f"{token_path.stem}.json"
            rollout = json.loads(rollout_path.read_text())
            source = pd.read_parquet(token_path).sort_values("token_position")
            response_ids = torch.tensor(source["token_id"].astype(int).to_numpy(), dtype=torch.long)
            prefix_ids = prompt_ids(student_tokenizer, rollout, enable_thinking)
            expected_prompt_length = int(rollout["prompt_len_tokens"])
            if prefix_ids.numel() != expected_prompt_length:
                raise ValueError(
                    f"prompt reconstruction mismatch for {token_path.stem}: "
                    f"expected {expected_prompt_length}, got {prefix_ids.numel()}"
                )
            full_ids = torch.cat([prefix_ids, response_ids])
            scores = score_generated_tokens(
                model,
                full_ids_cpu=full_ids,
                prompt_len=expected_prompt_length,
                device="cuda",
                logit_chunk_size=logit_chunk_size,
                compute_entropy=False,
                compute_exact_rank=False,
            )
            scored = pd.DataFrame(
                {
                    "token_position": source["token_position"].astype(int).to_numpy(),
                    "token_id": response_ids.numpy(),
                    f"{teacher_key}_logprob": scores.logprob,
                    f"{teacher_key}_prob": scores.prob,
                }
            )
            temporary = destination.with_suffix(".tmp.parquet")
            scored.to_parquet(temporary, index=False)
            temporary.replace(destination)
            print(f"{teacher_key}: {index}/{len(token_paths)} {token_path.stem}", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def combine_scores(source_run: Path, output_dir: Path) -> Path:
    combined = []
    for token_path in sorted((source_run / "tokens").glob("*.parquet")):
        stem = token_path.stem
        source = pd.read_parquet(token_path).sort_values("token_position")
        keep = source[
            [
                "problem_local_index",
                "problem_source_index",
                "problem_id",
                "rollout_id",
                "token_position",
                "token_id",
                "token_text",
                "student_prob",
                "student_logprob",
            ]
        ].copy()
        for teacher_key in ("teacher4b", "teacher8b"):
            scored = pd.read_parquet(output_dir / f"scores_{teacher_key}" / token_path.name)
            keep = keep.merge(scored, on=["token_position", "token_id"], validate="one_to_one")
        rollout = json.loads((source_run / "rollouts" / f"{stem}.json").read_text())
        try:
            correct = bool(grade_answer_verl(str(rollout["response_text"]), str(rollout["answer"])))
        except Exception as error:
            print(f"WARNING: grading failed for {stem}: {error}", flush=True)
            correct = False
        keep["sequence_id"] = stem
        keep["correct"] = correct
        keep["response_length"] = int(rollout["response_len_tokens"])
        combined.append(keep)
    output_path = output_dir / "token_level_teacher_comparison.parquet"
    frame = pd.concat(combined, ignore_index=True)
    temporary = output_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output_path)
    return output_path


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.source_run / "manifest.json").read_text())
    enable_thinking = bool(manifest["config"]["prompt"].get("enable_thinking", True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    student_tokenizer = load_tokenizer(str(args.student_tokenizer))

    score_teacher(
        teacher_path=args.teacher_4b,
        teacher_key="teacher4b",
        source_run=args.source_run,
        output_dir=args.output_dir,
        student_tokenizer=student_tokenizer,
        enable_thinking=enable_thinking,
        logit_chunk_size=args.logit_chunk_size,
    )
    score_teacher(
        teacher_path=args.teacher_8b,
        teacher_key="teacher8b",
        source_run=args.source_run,
        output_dir=args.output_dir,
        student_tokenizer=student_tokenizer,
        enable_thinking=enable_thinking,
        logit_chunk_size=args.logit_chunk_size,
    )
    combined_path = combine_scores(args.source_run, args.output_dir)
    write_json(
        args.output_dir / "scoring_manifest.json",
        {
            "source_run": str(args.source_run),
            "fixed_student_rollout": manifest,
            "student_tokenizer": str(args.student_tokenizer),
            "teacher4b": str(args.teacher_4b),
            "teacher8b": str(args.teacher_8b),
            "combined_token_scores": str(combined_path),
            "note": "No rollout was regenerated; both teachers scored identical fixed response token IDs.",
        },
    )
    print(f"SCORING COMPLETE: {combined_path}", flush=True)


if __name__ == "__main__":
    main()
