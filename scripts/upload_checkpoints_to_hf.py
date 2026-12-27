#!/usr/bin/env python3
"""Upload retained OPD checkpoints to private Hugging Face model repos.

Each repo holds one Megatron torch_dist checkpoint laid out so the directory
can be passed to `--load` after download: `iter_XXXXXXX/`,
`latest_checkpointed_iteration.txt`, the retention record and a README.
Nothing local is modified or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

# (output dir, kept step, repo name, method, student, teacher, note)
CHECKPOINTS = [
    ("qwen3-1.7b-qwen3-8b-dapo-opd-vanilla-60-s1234-avg8", 59,
     "qwen3-1.7b-opd-vanilla-teacher-qwen3-8b-dapo-step59",
     "Vanilla OPD (sampled reverse KL)", "Qwen3-1.7B", "Qwen3-8B fine-tuned with RL on DAPO-Math-17K", "non-thinking"),
    ("qwen3-1.7b-qwen3-8b-dapo-opd-bernoulli-60-s1234-avg8", 119,
     "qwen3-1.7b-opd-bernoulli-teacher-qwen3-8b-dapo-step119",
     "Bernoulli OPD", "Qwen3-1.7B", "Qwen3-8B fine-tuned with RL on DAPO-Math-17K", "non-thinking"),
    ("deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16", 99,
     "deepseek-r1-distill-qwen-1.5b-opd-vanilla-teacher-deepseek-r1-distill-qwen-7b-step99",
     "Vanilla OPD (sampled reverse KL)", "DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B", "thinking"),
    ("deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16", 299,
     "deepseek-r1-distill-qwen-1.5b-opd-bernoulli-teacher-deepseek-r1-distill-qwen-7b-step299",
     "Bernoulli OPD", "DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B", "thinking"),
    ("deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-vanilla-thinking-200-s1234-avg16", 159,
     "deepseek-r1-distill-qwen-1.5b-opd-vanilla-teacher-skywork-or1-math-7b-step159",
     "Vanilla OPD (sampled reverse KL)", "DeepSeek-R1-Distill-Qwen-1.5B", "Skywork-OR1-Math-7B", "thinking"),
    ("deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-bernoulli-thinking-200-s1234-avg16", 199,
     "deepseek-r1-distill-qwen-1.5b-opd-bernoulli-teacher-skywork-or1-math-7b-step199",
     "Bernoulli OPD", "DeepSeek-R1-Distill-Qwen-1.5B", "Skywork-OR1-Math-7B", "thinking"),
]

TOPK = [
    ("qwen3-1.7b-opd-topk-forward-kl-k32-all-40-s1234", 39,
     "qwen3-1.7b-opd-topk-forward-kl-k32-teacher-qwen3-4b-step39",
     "Top-K forward KL OPD (K=32 plus an 'other' class), 40-step rerun", "Qwen3-1.7B", "Qwen3-4B-Instruct-2507", "non-thinking"),
    ("qwen3-1.7b-opd-topk-forward-kl-k32-all-200-s1234", 79,
     "qwen3-1.7b-opd-topk-forward-kl-k32-teacher-qwen3-4b-step79",
     "Top-K forward KL OPD (K=32 plus an 'other' class)", "Qwen3-1.7B", "Qwen3-4B-Instruct-2507", "non-thinking"),
    ("qwen3-1.7b-opd-topk-reverse-kl-k32-all-200-s1234", 99,
     "qwen3-1.7b-opd-topk-reverse-kl-k32-teacher-qwen3-4b-step99",
     "Top-K reverse KL OPD (K=32 plus an 'other' class)", "Qwen3-1.7B", "Qwen3-4B-Instruct-2507", "non-thinking"),
]
MAIN = [
    ("qwen3-1.7b-opd-highconf-p0p9-validnorm-bernoulli-100-s1234-avg8", 59,
     "qwen3-1.7b-opd-bernoulli-highconf-p0.9-teacher-qwen3-4b-step59",
     "Bernoulli OPD trained only on tokens with student probability > 0.9 (loss normalised over selected tokens)",
     "Qwen3-1.7B", "Qwen3-4B-Instruct-2507", "non-thinking"),
]
# Checkpoints already converted to transformers format: (output dir, step, repo name, method)
MAIN_HF = [
    ("qwen3-1.7b-opd-vanilla-all-700-4b", 119, "qwen3-1.7b-opd-vanilla-teacher-qwen3-4b-step119",
     "Vanilla OPD (sampled reverse KL)"),
    ("qwen3-1.7b-opd-bernoulli-all-700-4b", 39, "qwen3-1.7b-opd-bernoulli-teacher-qwen3-4b-step39", "Bernoulli OPD"),
]
GROUPS = {"other-settings": CHECKPOINTS, "topk": TOPK, "main": MAIN}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def readme(repo, method, student, teacher, mode, step, retention, files) -> str:
    score = retention.get("best_score")
    score_line = f"- AIME24 score used to select this checkpoint: {100 * score:.2f}%\n" if isinstance(score, float) else ""
    listing = "\n".join(f"| `{name}` | {size} | `{digest}` |" for name, size, digest in files)
    return f"""---
library_name: megatron
tags:
- on-policy-distillation
---

# {repo}

Student checkpoint from on-policy distillation (OPD) on DAPO-Math-17K.

- Method: {method}
- Student (initial weights): {student}
- Teacher: {teacher}
- Mode: {mode}
- Training step of this checkpoint: {step} (0-indexed rollout id; `iter_{step:07d}`)
- Training seed: 1234
{score_line}
## Format

This is a **Megatron-LM `torch_dist` checkpoint**, model weights only (no optimizer state),
not a `transformers` checkpoint. The repository root can be used directly as a `--load`
directory: it contains `iter_{step:07d}/` and `latest_checkpointed_iteration.txt`.

```bash
hf download <owner>/{repo} --local-dir ./{repo}
# then pass  --load ./{repo}  to the trainer / evaluation script
```

To get a `transformers` checkpoint, convert with the Slime tool
`tools/convert_torch_dist_to_hf.py`, giving `iter_{step:07d}` as input and the original
{student} Hugging Face directory as the source of config and tokenizer.

## Files and checksums

| file | bytes | sha256 |
|---|---:|---|
{listing}
"""


HF_README = """---
library_name: transformers
base_model: Qwen/Qwen3-1.7B
tags:
- on-policy-distillation
---

# {repo}

Student checkpoint from on-policy distillation (OPD) on DAPO-Math-17K, main setting.

- Method: {method}
- Student (initial weights): Qwen3-1.7B
- Teacher: Qwen3-4B-Instruct-2507
- Mode: non-thinking
- Training step of this checkpoint: {step} (0-indexed rollout id)
- Training seed: 1234
- AIME24 Avg@32 used to select this checkpoint: {score}

## Format

`transformers` safetensors, model weights only (310 weight tensors, tokenizer included).
It was converted from the Megatron checkpoint of the same step; `conversion_record.json`
keeps the forward-pass checksum recorded at conversion time.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("<owner>/{repo}")
tokenizer = AutoTokenizer.from_pretrained("<owner>/{repo}")
```

To evaluate or continue training with Slime, convert back with `tools/convert_hf_to_torch_dist.py`.

## Files and checksums

| file | bytes | sha256 |
|---|---:|---|
{listing}
"""


def upload_hf_models(api, owner, outputs_root, manifest):
    skip = {"README.md", "conversion_record.json"}
    for out_dir, step, repo, method in MAIN_HF:
        root = outputs_root / out_dir
        model_dir = root / "model_only_hf" / f"step_{step:07d}"
        if not model_dir.is_dir():
            raise SystemExit(f"missing model: {out_dir}/model_only_hf/step_{step:07d}")
        local = sorted(p for p in model_dir.iterdir() if p.is_file() and p.name not in skip)
        files = [(p.name, p.stat().st_size, sha256(p)) for p in local]
        retention = json.loads((root / "checkpoint_retention.full_state_removed.json").read_text())
        record = json.loads((model_dir / "conversion_record.json").read_text())
        record = {k: v for k, v in record.items() if k not in ("source_checkpoint", "model_dir")}
        score = retention.get("best_score")
        listing = "\n".join(f"| `{n}` | {b} | `{d}` |" for n, b, d in files)

        repo_id = f"{owner}/{repo}"
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(model_dir), ignore_patterns=sorted(skip),
                          commit_message=f"Add step {step} weights and tokenizer")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "README.md").write_text(HF_README.format(
                repo=repo, method=method, step=step,
                score=f"{100 * score:.2f}%" if isinstance(score, float) else "n/a", listing=listing))
            (tmp / "conversion_record.json").write_text(json.dumps(record, indent=2) + "\n")
            (tmp / "checkpoint_retention.json").write_text(json.dumps(retention, indent=2) + "\n")
            api.upload_folder(repo_id=repo_id, folder_path=str(tmp), commit_message="Add README and records")

        remote = {s.rfilename: s for s in api.model_info(repo_id, files_metadata=True).siblings}
        ok = True
        for name, size, digest in files:
            entry = remote.get(name)
            remote_sha = getattr(entry.lfs, "sha256", None) if entry is not None and entry.lfs else None
            if entry is None or entry.size != size or (remote_sha is not None and remote_sha != digest):
                ok = False
                print(f"MISMATCH {repo}: {name}")
        manifest.append({"repo": repo, "output_dir": out_dir, "step": step, "verified": ok, "format": "transformers",
                         "local_dir": f"model_only_hf/step_{step:07d}",
                         "files": [{"name": n, "bytes": b, "sha256": d} for n, b, d in files]})
        print(f"{'VERIFIED' if ok else 'FAILED  '} {repo} ({len(files)} files, {sum(b for _, b, _ in files) / 1e9:.2f} GB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--group", default="other-settings", choices=sorted(GROUPS))
    args = parser.parse_args()

    api = HfApi()
    owner = api.whoami()["name"]
    manifest = []
    for out_dir, step, repo, method, student, teacher, mode in GROUPS[args.group]:
        root = args.outputs_root / out_dir
        ckpt = root / f"iter_{step:07d}"
        if not ckpt.is_dir():
            raise SystemExit(f"missing checkpoint: {out_dir}/iter_{step:07d}")
        local = sorted(p for p in ckpt.iterdir() if p.is_file())
        files = [(f"iter_{step:07d}/{p.name}", p.stat().st_size, sha256(p)) for p in local]
        retention_path = root / "checkpoint_retention.json"
        retention = json.loads(retention_path.read_text()) if retention_path.exists() else {}

        repo_id = f"{owner}/{repo}"
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(ckpt), path_in_repo=f"iter_{step:07d}",
                          commit_message=f"Add iter_{step:07d}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "latest_checkpointed_iteration.txt").write_text(f"{step}\n")
            (tmp / "README.md").write_text(readme(repo, method, student, teacher, mode, step, retention, files))
            if retention:
                (tmp / "checkpoint_retention.json").write_text(json.dumps(retention, indent=2) + "\n")
            api.upload_folder(repo_id=repo_id, folder_path=str(tmp), commit_message="Add README and checkpoint pointers")

        remote = {s.rfilename: s for s in api.model_info(repo_id, files_metadata=True).siblings}
        ok = True
        for name, size, digest in files:
            entry = remote.get(name)
            remote_sha = getattr(entry.lfs, "sha256", None) if entry is not None and entry.lfs else None
            if entry is None or entry.size != size or (remote_sha is not None and remote_sha != digest):
                ok = False
                print(f"MISMATCH {repo}: {name} local={size}/{digest[:12]} remote={getattr(entry, 'size', None)}/{remote_sha}")
        manifest.append({"repo": repo, "output_dir": out_dir, "step": step, "verified": ok,
                         "files": [{"name": n, "bytes": s, "sha256": d} for n, s, d in files]})
        print(f"{'VERIFIED' if ok else 'FAILED  '} {repo} ({len(files)} files, {sum(s for _, s, _ in files) / 1e9:.2f} GB)", flush=True)

    if args.group == "main":
        upload_hf_models(api, owner, args.outputs_root, manifest)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n")
    if not all(m["verified"] for m in manifest):
        raise SystemExit("at least one upload did not verify")
    print("ALL UPLOADS VERIFIED")


if __name__ == "__main__":
    main()
