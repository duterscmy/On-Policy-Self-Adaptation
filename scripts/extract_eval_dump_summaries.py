#!/usr/bin/env python3
"""Extract small text summaries from saved rollout dumps (`*.pt`).

For every dump under --results-root that holds a list of samples, write a JSON
with accuracy, pass@k, response-length statistics, truncation rate and
per-problem correct counts, grouped by benchmark. Nothing is deleted or
modified; the point is that the numbers survive without the large dumps.

Correctness uses the reward stored in the dump (the value the evaluation
reported at the time); answers are not re-graded.
"""

from __future__ import annotations

import argparse
import json
import statistics
import traceback
from collections import defaultdict
from pathlib import Path

import torch

DATASETS = {
    "aime24": "aime-2024/aime-2024.jsonl",
    "aime25": "aime-2025/aime-2025.jsonl",
    "hmmt25": "hmmt-feb-2025/hmmt-feb-2025.jsonl",
    "amc23": "amc-2023/amc-2023.jsonl",
    "math500": "math-500/math-500.jsonl",
}


def question_text(prompt) -> str:
    if isinstance(prompt, list):
        return " ".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    return str(prompt)


def load_questions(data_root: Path) -> list[tuple[str, int, str]]:
    questions = []
    for name, rel in DATASETS.items():
        path = data_root / rel
        if not path.exists():
            continue
        with path.open() as handle:
            for index, line in enumerate(handle):
                row = json.loads(line)
                text = question_text(row.get("prompt", "")).strip()
                if text:
                    questions.append((name, index, text))
    return questions


def reward_value(reward) -> float | None:
    if isinstance(reward, bool):
        return float(reward)
    if isinstance(reward, (int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "acc", "accuracy", "correct"):
            if isinstance(reward.get(key), (int, float, bool)):
                return float(reward[key])
    return None


def status_name(status) -> str:
    value = getattr(status, "value", status)
    return str(value) if value is not None else "unknown"


def summarize_group(samples: list[dict]) -> dict:
    lengths = [int(s.get("response_length") or 0) for s in samples]
    rewards = [reward_value(s.get("reward")) for s in samples]
    graded = [r for r in rewards if r is not None]
    statuses = defaultdict(int)
    for sample in samples:
        statuses[status_name(sample.get("status"))] += 1

    problems: dict[str, dict] = {}
    for sample, reward in zip(samples, rewards, strict=True):
        key = sample["_problem_key"]
        entry = problems.setdefault(
            key,
            {"problem_index": sample.get("_problem_index"), "label": sample.get("label"), "n": 0, "correct": 0,
             "length_sum": 0, "truncated": 0},
        )
        entry["n"] += 1
        entry["correct"] += int(bool(reward and reward > 0))
        entry["length_sum"] += int(sample.get("response_length") or 0)
        entry["truncated"] += int(status_name(sample.get("status")) == "truncated")

    per_problem = sorted(
        (
            {
                "problem_index": e["problem_index"],
                "label": None if e["label"] is None else str(e["label"])[:80],
                "n": e["n"],
                "correct": e["correct"],
                "mean_length": e["length_sum"] / e["n"],
                "truncated": e["truncated"],
            }
            for e in problems.values()
        ),
        key=lambda e: (e["problem_index"] is None, e["problem_index"] if e["problem_index"] is not None else 0),
    )
    counts = sorted({e["n"] for e in per_problem})
    total = len(samples)
    return {
        "samples": total,
        "problems": len(per_problem),
        "samples_per_problem": counts,
        "graded_samples": len(graded),
        "accuracy": (sum(1 for r in graded if r > 0) / len(graded)) if graded else None,
        "mean_reward": (sum(graded) / len(graded)) if graded else None,
        "pass_at_all": (sum(1 for e in per_problem if e["correct"] > 0) / len(per_problem)) if per_problem else None,
        "response_length_mean": (sum(lengths) / total) if total else None,
        "response_length_median": statistics.median(lengths) if lengths else None,
        "response_length_max": max(lengths) if lengths else None,
        "response_length_min": min(lengths) if lengths else None,
        "truncated_ratio": (statuses.get("truncated", 0) / total) if total else None,
        "status_counts": dict(statuses),
        "per_problem": per_problem,
    }


def find_samples(payload):
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return payload["samples"], payload.get("rollout_id")
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and "response" in payload[0]:
        return payload, None
    return None, None


def describe(payload) -> dict:
    info = {"type": type(payload).__name__}
    if isinstance(payload, dict):
        info["keys"] = [str(k) for k in list(payload.keys())[:40]]
    elif isinstance(payload, (list, tuple)):
        info["length"] = len(payload)
        if payload:
            info["element_type"] = type(payload[0]).__name__
            if isinstance(payload[0], dict):
                info["element_keys"] = [str(k) for k in list(payload[0].keys())[:40]]
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    questions = load_questions(args.data_root)
    index_rows = []
    for path in sorted(args.results_root.rglob("*.pt")):
        rel = path.relative_to(args.results_root)
        record: dict = {"source": str(rel), "bytes": path.stat().st_size}
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            samples, rollout_id = find_samples(payload)
            if samples is None:
                record["kind"] = "not_a_sample_dump"
                record["structure"] = describe(payload)
            else:
                record["kind"] = "sample_dump"
                samples = [s.to_dict() if hasattr(s, "to_dict") else s for s in samples]
                record["rollout_id"] = rollout_id
                record["sample_keys"] = sorted(str(k) for k in samples[0].keys()) if samples else []
                cache: dict[str, tuple[str, int | None]] = {}
                groups: dict[str, list[dict]] = defaultdict(list)
                for sample in samples:
                    if not isinstance(sample, dict):
                        continue
                    text = question_text(sample.get("prompt", ""))
                    if text not in cache:
                        match = ("unmatched", None)
                        for name, index, question in questions:
                            if question in text:
                                match = (name, index)
                                break
                        cache[text] = match
                    name, index = cache[text]
                    sample["_problem_index"] = index
                    sample["_problem_key"] = f"{name}:{index}" if index is not None else f"prompt:{hash(text)}"
                    groups[name].append(sample)
                record["datasets"] = {name: summarize_group(group) for name, group in groups.items()}
            del payload
        except Exception as error:  # keep going: one unreadable dump must not lose the rest
            record["kind"] = "error"
            record["error"] = f"{type(error).__name__}: {error}"[:500]
            record["traceback_tail"] = traceback.format_exc()[-800:]

        out_path = args.output_root / rel.with_suffix(".json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
        for name, summary in (record.get("datasets") or {}).items():
            index_rows.append((str(rel), name, summary))
        if record["kind"] != "sample_dump":
            index_rows.append((str(rel), record["kind"], None))
        print(f"{record['kind']:18s} {rel}", flush=True)

    lines = [
        "# Summaries extracted from rollout dumps",
        "",
        "Generated by `scripts/extract_eval_dump_summaries.py`. Accuracy uses the reward stored in each dump.",
        "Training rollouts of OPD runs carry no task reward, so their accuracy is 0 or empty by construction.",
        "",
        "| dump | benchmark | samples | per problem | accuracy % | pass % | mean length | median length | truncated % |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rel, name, summary in index_rows:
        if summary is None:
            lines.append(f"| `{rel}` | ({name}) | | | | | | | |")
            continue
        fmt = lambda value, scale=1.0, digits=2: "" if value is None else f"{scale * value:.{digits}f}"
        lines.append(
            f"| `{rel}` | {name} | {summary['samples']} | {summary['samples_per_problem']} | "
            f"{fmt(summary['accuracy'], 100)} | {fmt(summary['pass_at_all'], 100)} | "
            f"{fmt(summary['response_length_mean'], 1, 0)} | {fmt(summary['response_length_median'], 1, 0)} | "
            f"{fmt(summary['truncated_ratio'], 100)} |"
        )
    (args.output_root / "INDEX.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(index_rows)} rows to {args.output_root / 'INDEX.md'}")


if __name__ == "__main__":
    main()
