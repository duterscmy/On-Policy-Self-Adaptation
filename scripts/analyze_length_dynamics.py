#!/usr/bin/env python3
"""Compare the answers of several checkpoints of one training run.

Reads rollout dumps (one per training stage, same problems) and reports where
the response length goes: token-frequency shifts, repetition, position of the
first committed answer, restart/self-check phrases and a per-problem
decomposition. Read-only; needs the tokenizer only to decode token ids.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

COMMIT_RE = re.compile(r"\\boxed\s*\{|^\W*(?:final\s+)?answer\W*:", re.IGNORECASE | re.MULTILINE)
PHRASES = {
    "wait": r"\bwait\b",
    "hmm": r"\bhmm+\b",
    "actually": r"\bactually\b",
    "alternatively": r"\balternatively\b",
    "another approach/way": r"\banother (?:approach|way|method)\b",
    "let me try / let's try": r"\blet(?:'s| me| us) try\b",
    "let me re-": r"\blet(?:'s| me| us) (?:re-?\w+|go back|start over)\b",
    "try again / start over": r"\b(?:try again|start over|start again)\b",
    "check / verify": r"\b(?:check|verify|double-check|sanity)\w*\b",
    "mistake / error / wrong": r"\b(?:mistake|error|wrong|incorrect)\w*\b",
    "but": r"\bbut\b",
    "however": r"\bhowever\b",
    "so": r"\bso\b",
    "therefore / thus / hence": r"\b(?:therefore|thus|hence)\b",
    "case": r"\bcase\b",
    "step": r"\bstep\b",
    "\\boxed": r"\\boxed",
}
PHRASE_RES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PHRASES.items()}


def reward_value(reward):
    if isinstance(reward, (bool, int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "acc", "accuracy", "correct"):
            if isinstance(reward.get(key), (int, float, bool)):
                return float(reward[key])
    return 0.0


def prompt_text(prompt):
    if isinstance(prompt, list):
        return " ".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    return str(prompt)


def repeated_ngram_fraction(ids, n):
    if len(ids) < n:
        return 0.0
    seen, repeated, total = set(), 0, len(ids) - n + 1
    for i in range(total):
        gram = tuple(ids[i : i + n])
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / total


def label_first_pos(text, label):
    label = str(label).strip()
    if not label:
        return None
    pattern = r"(?<![\d.])" + re.escape(label) + r"(?![\d.])" if re.fullmatch(r"[\d.]+", label) else re.escape(label)
    match = re.search(pattern, text)
    return match.start() if match else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def analyse_stage(samples, max_len):
    rows = []
    unigram = Counter()
    for sample in samples:
        if hasattr(sample, "to_dict"):
            sample = sample.to_dict()
        text = str(sample.get("response") or "")
        n = int(sample.get("response_length") or 0)
        tokens = list(sample.get("tokens") or [])
        ids = [int(t) for t in tokens[-n:]] if n and len(tokens) >= n else []
        unigram.update(ids)
        status = getattr(sample.get("status"), "value", sample.get("status"))
        truncated = str(status) == "truncated" or n >= max_len
        per_char = n / len(text) if text else 0.0
        commits = [m.start() for m in COMMIT_RE.finditer(text)]
        first_commit = commits[0] if commits else None
        last_commit = commits[-1] if commits else None
        label_pos = label_first_pos(text, sample.get("label"))
        lines = [line.strip() for line in text.split("\n") if len(line.strip()) >= 20]
        line_counts = Counter(lines)
        dup_lines = sum(c - 1 for c in line_counts.values())
        phrases = {name: len(regex.findall(text)) for name, regex in PHRASE_RES.items()}
        raw = text.encode("utf-8", "ignore")
        rows.append(
            {
                "problem": prompt_text(sample.get("prompt", "")),
                "label": sample.get("label"),
                "correct": reward_value(sample.get("reward")) > 0,
                "length": n,
                "truncated": truncated,
                "commits": len(commits),
                "tokens_before_first_commit": None if first_commit is None else first_commit * per_char,
                "tokens_after_first_commit": None if first_commit is None else (len(text) - first_commit) * per_char,
                "tokens_after_last_commit": None if last_commit is None else (len(text) - last_commit) * per_char,
                "tokens_before_label": None if label_pos is None else label_pos * per_char,
                "tokens_after_label": None if label_pos is None else (len(text) - label_pos) * per_char,
                "rep20": repeated_ngram_fraction(ids, 20),
                "rep50": repeated_ngram_fraction(ids, 50),
                "distinct_token_ratio": (len(set(ids)) / len(ids)) if ids else None,
                "dup_line_fraction": (dup_lines / len(lines)) if lines else 0.0,
                "lines": text.count("\n") + 1,
                "compression_ratio": (len(zlib.compress(raw, 6)) / len(raw)) if raw else None,
                "phrases": phrases,
                "tail": text[-300:],
            }
        )
    return rows, unigram


def summarise(rows):
    def subset(pred):
        return [r for r in rows if pred(r)]

    def block(group):
        total_tokens = sum(r["length"] for r in group)
        out = {
            "n": len(group),
            "accuracy": mean([float(r["correct"]) for r in group]),
            "length_mean": mean([r["length"] for r in group]),
            "length_median": median([r["length"] for r in group]),
            "truncated_ratio": mean([float(r["truncated"]) for r in group]),
            "has_commit_ratio": mean([float(r["commits"] > 0) for r in group]),
            "commits_mean": mean([r["commits"] for r in group]),
            "tokens_before_first_commit_median": median([r["tokens_before_first_commit"] for r in group]),
            "tokens_after_first_commit_median": median([r["tokens_after_first_commit"] for r in group]),
            "tokens_after_first_commit_mean": mean([r["tokens_after_first_commit"] for r in group]),
            "tokens_after_last_commit_median": median([r["tokens_after_last_commit"] for r in group]),
            "rep20_mean": mean([r["rep20"] for r in group]),
            "rep20_median": median([r["rep20"] for r in group]),
            "rep50_mean": mean([r["rep50"] for r in group]),
            "rep20_over_half_ratio": mean([float(r["rep20"] > 0.5) for r in group]),
            "distinct_token_ratio_median": median([r["distinct_token_ratio"] for r in group]),
            "dup_line_fraction_mean": mean([r["dup_line_fraction"] for r in group]),
            "lines_mean": mean([r["lines"] for r in group]),
            "tokens_per_line": (total_tokens / sum(r["lines"] for r in group)) if group else None,
            "compression_ratio_median": median([r["compression_ratio"] for r in group]),
            "phrases_per_response": {k: mean([r["phrases"][k] for r in group]) for k in PHRASES},
            "phrases_per_1k_tokens": {
                k: (1000 * sum(r["phrases"][k] for r in group) / total_tokens) if total_tokens else None for k in PHRASES
            },
        }
        correct = [r for r in group if r["correct"]]
        out["correct_tokens_before_label_median"] = median([r["tokens_before_label"] for r in correct])
        out["correct_tokens_after_label_median"] = median([r["tokens_after_label"] for r in correct])
        out["correct_tokens_after_label_mean"] = mean([r["tokens_after_label"] for r in correct])
        return out

    return {
        "all": block(rows),
        "correct": block(subset(lambda r: r["correct"])),
        "incorrect": block(subset(lambda r: not r["correct"])),
        "completed": block(subset(lambda r: not r["truncated"])),
        "truncated": block(subset(lambda r: r["truncated"])),
    }


def per_problem(rows):
    table = defaultdict(list)
    for r in rows:
        table[r["problem"]].append(r)
    return {
        p: {
            "label": str(g[0]["label"]),
            "n": len(g),
            "correct": sum(r["correct"] for r in g),
            "length_mean": mean([r["length"] for r in g]),
            "truncated": sum(r["truncated"] for r in g),
            "rep20_mean": mean([r["rep20"] for r in g]),
        }
        for p, g in table.items()
    }


def token_shift(count_a, count_b, n_a, n_b, tokenizer, top):
    total_a, total_b = sum(count_a.values()), sum(count_b.values())
    vocab = set(count_a) | set(count_b)
    by_count, by_ratio = [], []
    for tok in vocab:
        a, b = count_a.get(tok, 0), count_b.get(tok, 0)
        per_resp_a, per_resp_b = a / n_a, b / n_b
        rate_a, rate_b = (a + 0.5) / (total_a + 1), (b + 0.5) / (total_b + 1)
        entry = {
            "token": tokenizer.decode([tok]),
            "id": tok,
            "per_response_a": per_resp_a,
            "per_response_b": per_resp_b,
            "per_1k_a": 1000 * a / total_a if total_a else 0.0,
            "per_1k_b": 1000 * b / total_b if total_b else 0.0,
            "delta_per_response": per_resp_b - per_resp_a,
            "log2_rate_ratio": math.log2(rate_b / rate_a),
        }
        by_count.append(entry)
        if a + b >= 200:
            by_ratio.append(entry)
    by_count.sort(key=lambda e: e["delta_per_response"])
    by_ratio.sort(key=lambda e: e["log2_rate_ratio"])
    return {
        "tokens_per_response_a": total_a / n_a,
        "tokens_per_response_b": total_b / n_b,
        "largest_count_decrease": by_count[:top],
        "largest_count_increase": by_count[-top:][::-1],
        "largest_rate_decrease": by_ratio[:top],
        "largest_rate_increase": by_ratio[-top:][::-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="append", required=True, help="label=path/to/dump.pt, in training order")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-response-len", type=int, default=32768)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    stages, rows_by, unigram_by = [], {}, {}
    for spec in args.stage:
        label, path = spec.split("=", 1)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        samples = payload["samples"] if isinstance(payload, dict) else payload
        rows_by[label], unigram_by[label] = analyse_stage(samples, args.max_response_len)
        stages.append(label)
        print(f"loaded {label}: {len(samples)} samples", flush=True)

    result = {"stages": stages, "max_response_len": args.max_response_len, "summary": {}, "per_problem": {}, "token_shift": {}}
    for label in stages:
        result["summary"][label] = summarise(rows_by[label])
        result["per_problem"][label] = per_problem(rows_by[label])
    for a, b in zip(stages, stages[1:]):
        result["token_shift"][f"{a}->{b}"] = token_shift(
            unigram_by[a], unigram_by[b], len(rows_by[a]), len(rows_by[b]), tokenizer, args.top
        )
    if len(stages) > 2:
        a, b = stages[0], stages[-1]
        result["token_shift"][f"{a}->{b}"] = token_shift(
            unigram_by[a], unigram_by[b], len(rows_by[a]), len(rows_by[b]), tokenizer, args.top
        )

    # Paired view: same problems, how correctness and length move between stages.
    result["transitions"] = {}
    for a, b in zip(stages, stages[1:]):
        pa, pb = result["per_problem"][a], result["per_problem"][b]
        shared = sorted(set(pa) & set(pb))
        deltas = sorted(((pb[p]["length_mean"] - pa[p]["length_mean"], p) for p in shared), reverse=True)
        total = sum(d for d, _ in deltas)
        result["transitions"][f"{a}->{b}"] = {
            "problems": len(shared),
            "mean_length_change": total / len(shared) if shared else None,
            "problems_longer": sum(d > 0 for d, _ in deltas),
            "problems_shorter": sum(d < 0 for d, _ in deltas),
            "share_of_change_from_top5_problems": (
                sum(d for d, _ in sorted(deltas, key=lambda x: abs(x[0]), reverse=True)[:5]) / total if total else None
            ),
            "rows": [
                {
                    "label": pa[p]["label"],
                    "length_a": pa[p]["length_mean"],
                    "length_b": pb[p]["length_mean"],
                    "correct_a": pa[p]["correct"],
                    "correct_b": pb[p]["correct"],
                    "n": pa[p]["n"],
                    "truncated_a": pa[p]["truncated"],
                    "truncated_b": pb[p]["truncated"],
                    "rep20_a": pa[p]["rep20_mean"],
                    "rep20_b": pb[p]["rep20_mean"],
                }
                for _, p in deltas
            ],
        }

    # A few raw endings per stage, so the commit/answer regexes can be checked by eye.
    result["example_tails"] = {
        label: [{"correct": r["correct"], "length": r["length"], "truncated": r["truncated"], "rep20": r["rep20"],
                 "commits": r["commits"], "tail": r["tail"]} for r in rows_by[label][:: max(1, len(rows_by[label]) // 6)][:6]]
        for label in stages
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {args.output_json}")


if __name__ == "__main__":
    main()
