#!/usr/bin/env bash
set -euo pipefail

# Convert the four Bernoulli checkpoint-dynamics snapshots from full Megatron
# distributed checkpoints into model-only Hugging Face safetensors. The full
# checkpoints are removed only after every converted model passes a CUDA
# forward-load validation.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="$OPSA_ROOT/slime-upstream"
SOURCE_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-120-dynamics-s1234"
ORIGIN_HF="$OPSA_ROOT/models/Qwen3-1.7B"
MODEL_ONLY_ROOT="$SOURCE_ROOT/model_only_hf"
CONVERTER="$SLIME_DIR/tools/convert_torch_dist_to_hf_parallel.py"
STEPS=(19 39 79 119)

export PYTHONUNBUFFERED=1
export PYTHONPATH="$OPSA_ROOT/Megatron-LM:$SLIME_DIR:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"

[[ -f "$CONVERTER" ]] || { echo "ERROR: missing converter: $CONVERTER" >&2; exit 1; }
[[ -f "$ORIGIN_HF/config.json" ]] || { echo "ERROR: missing origin HF model: $ORIGIN_HF" >&2; exit 1; }
mkdir -p "$MODEL_ONLY_ROOT"

cd "$SLIME_DIR"
for step in "${STEPS[@]}"; do
  printf -v source_dir '%s/iter_%07d' "$SOURCE_ROOT" "$step"
  printf -v output_dir '%s/step_%07d' "$MODEL_ONLY_ROOT" "$step"
  [[ -f "$source_dir/.metadata" ]] || { echo "ERROR: missing full checkpoint: $source_dir" >&2; exit 1; }

  if [[ -f "$output_dir/model.safetensors.index.json" && -f "$output_dir/config.json" ]]; then
    echo "Model-only conversion already present; will revalidate: $output_dir"
    continue
  fi
  [[ ! -e "$output_dir" ]] || {
    echo "ERROR: incomplete output already exists; refusing to overwrite: $output_dir" >&2
    exit 1
  }

  temporary_dir="$MODEL_ONLY_ROOT/.step_$(printf '%07d' "$step").tmp-${SLURM_JOB_ID:-manual}"
  [[ ! -e "$temporary_dir" ]] || {
    echo "ERROR: temporary output already exists: $temporary_dir" >&2
    exit 1
  }
  python3 "$CONVERTER" \
    --input-dir "$source_dir" \
    --output-dir "$temporary_dir" \
    --origin-hf-dir "$ORIGIN_HF" \
    --vocab-size 151936 \
    --load-max-workers 1 \
    --save-max-workers 4
  mv "$temporary_dir" "$output_dir"
done

export SOURCE_ROOT MODEL_ONLY_ROOT ORIGIN_HF
python3 - <<'PY_VALIDATE'
import gc
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

source_root = Path(os.environ["SOURCE_ROOT"])
model_only_root = Path(os.environ["MODEL_ONLY_ROOT"])
origin_hf = Path(os.environ["ORIGIN_HF"])
steps = (19, 39, 79, 119)
tokenizer = AutoTokenizer.from_pretrained(origin_hf, trust_remote_code=True)
inputs = tokenizer("Check that one plus one equals", return_tensors="pt").to("cuda")
records = []

for step in steps:
    model_dir = model_only_root / f"step_{step:07d}"
    index_path = model_dir / "model.safetensors.index.json"
    config_path = model_dir / "config.json"
    if not index_path.is_file() or not config_path.is_file():
        raise RuntimeError(f"incomplete converted model: {model_dir}")
    index = json.loads(index_path.read_text())
    shard_names = sorted(set(index["weight_map"].values()))
    missing = [name for name in shard_names if not (model_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"missing safetensor shards for step {step}: {missing}")

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs).logits[:, -1, :].float()
    if logits.shape[-1] != 151936 or not torch.isfinite(logits).all():
        raise RuntimeError(f"invalid forward result for step {step}: {tuple(logits.shape)}")
    records.append(
        {
            "step": step,
            "model_dir": str(model_dir),
            "num_weight_keys": len(index["weight_map"]),
            "num_safetensor_shards": len(shard_names),
            "safetensor_bytes": sum((model_dir / name).stat().st_size for name in shard_names),
            "forward_logit_checksum": float(logits.sum().item()),
            "cuda_forward_valid": True,
        }
    )
    del model, logits
    gc.collect()
    torch.cuda.empty_cache()

manifest = {
    "source": str(source_root),
    "format": "Hugging Face safetensors, model weights only",
    "optimizer_state_retained": False,
    "original_training_resumption_supported": False,
    "models": records,
}
temporary = model_only_root / "conversion_manifest.json.tmp"
temporary.write_text(json.dumps(manifest, indent=2) + "\n")
temporary.replace(model_only_root / "conversion_manifest.json")
print(json.dumps(manifest, indent=2), flush=True)
PY_VALIDATE

[[ -f "$MODEL_ONLY_ROOT/conversion_manifest.json" ]] || {
  echo "ERROR: validation manifest is missing; retaining all full checkpoints" >&2
  exit 1
}

# Destructive phase: every target is an explicit, validated checkpoint in the
# fixed dynamics directory. This is intentionally unreachable unless all four
# converted models passed the CUDA load/forward check above.
for step in "${STEPS[@]}"; do
  printf -v source_dir '%s/iter_%07d' "$SOURCE_ROOT" "$step"
  printf -v output_dir '%s/step_%07d' "$MODEL_ONLY_ROOT" "$step"
  [[ -f "$output_dir/model.safetensors.index.json" ]] || {
    echo "ERROR: validation target disappeared: $output_dir" >&2
    exit 1
  }
  rm -rf -- "$source_dir"
done

if [[ -f "$SOURCE_ROOT/latest_checkpointed_iteration.txt" ]]; then
  mv "$SOURCE_ROOT/latest_checkpointed_iteration.txt" "$SOURCE_ROOT/latest_checkpointed_iteration.full_state_removed.txt"
fi
if [[ -f "$SOURCE_ROOT/checkpoint_retention.json" ]]; then
  mv "$SOURCE_ROOT/checkpoint_retention.json" "$SOURCE_ROOT/checkpoint_retention.full_state_removed.json"
fi

du -sh "$SOURCE_ROOT" "$MODEL_ONLY_ROOT"
echo "MODEL-ONLY CONVERSION COMPLETE; FULL OPTIMIZER-BEARING CHECKPOINTS REMOVED"
