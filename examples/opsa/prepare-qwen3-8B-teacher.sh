#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
MODEL_DIR="${MODEL_DIR:-$OPSA_ROOT/models/Qwen3-8B}"

export MODEL_DIR
python3 - <<'PY'
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

model_dir = Path(os.environ["MODEL_DIR"])
model_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="Qwen/Qwen3-8B",
    local_dir=model_dir,
    max_workers=8,
)

config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
index_path = model_dir / "model.safetensors.index.json"
if not index_path.is_file():
    raise RuntimeError(f"missing weight index: {index_path}")
index = json.loads(index_path.read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model_dir / name).is_file()]
if missing:
    raise RuntimeError(f"missing weight shards: {missing}")
print(
    json.dumps(
        {
            "model_dir": str(model_dir),
            "model_type": config.model_type,
            "vocab_size": config.vocab_size,
            "tokenizer_size": len(tokenizer),
            "num_weight_shards": len(shards),
            "weight_bytes": sum((model_dir / name).stat().st_size for name in shards),
            "validated": True,
        },
        indent=2,
    ),
    flush=True,
)
PY
