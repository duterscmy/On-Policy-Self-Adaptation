#!/usr/bin/env python3
"""Upload the results directory (rollout dumps and summaries) to a private
Hugging Face dataset repo, keeping the directory layout. Read-only locally."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

README = """---
tags:
- on-policy-distillation
---

# OPD evaluation rollouts and analysis results

Raw result files from on-policy distillation experiments, one directory per evaluation
or analysis run; directory names follow `<student>-<teacher/method>-<step>-<eval setting>`.

- `*.pt` files are `torch.save` dumps: `{"rollout_id": ..., "samples": [...]}`, each sample a
  dict with `prompt`, `response`, `tokens`, `response_length`, `label`, `reward`, `status`
  and per-token log-probabilities. They are Python pickles: load them only in an
  environment you trust, with `torch.load(path, weights_only=False)`.
- `.json` / `.csv` / `.md` files are the summaries computed from those dumps.

Text summaries of every dump (accuracy, lengths, truncation, per-problem counts) are kept
with the code under `experiment_log/extracted/`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--repo-name", default="opd-eval-rollouts")
    args = parser.parse_args()

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{args.repo_name}"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    api.upload_large_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(args.results_root), private=True)

    remote = {s.rfilename: s.size for s in api.dataset_info(repo_id, files_metadata=True).siblings}
    local = {str(p.relative_to(args.results_root)): p.stat().st_size
             for p in args.results_root.rglob("*") if p.is_file() and ".cache" not in p.parts}
    missing = [n for n, size in local.items() if remote.get(n) != size]
    print(f"local files {len(local)}, {sum(local.values()) / 1e9:.2f} GB; remote files {len(remote)}; not matching {len(missing)}")
    for name in missing[:30]:
        print("NOT MATCHING", name, local[name], remote.get(name))
    if missing:
        raise SystemExit("upload incomplete")
    print("RESULTS UPLOAD VERIFIED")


if __name__ == "__main__":
    main()
