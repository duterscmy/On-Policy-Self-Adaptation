#!/usr/bin/env bash
set -euo pipefail

# Convert selected optimizer-bearing Qwen3-1.7B Megatron checkpoints into
# model-only Hugging Face safetensors. Each source checkpoint is deleted only
# after its own converted weights pass a CUDA load/forward validation.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="$OPSA_ROOT/slime-upstream"
OUTPUTS_ROOT="$OPSA_ROOT/outputs"
ORIGIN_HF="${ORIGIN_HF:-$OPSA_ROOT/models/Qwen3-1.7B}"
VOCAB_SIZE="${VOCAB_SIZE:-151936}"
CONVERTER="$SLIME_DIR/tools/convert_torch_dist_to_hf_parallel.py"

DEFAULT_TARGETS=(
  "qwen3-1.7b-opd-vanilla-all-700-4b:119"
  "qwen3-1.7b-opd-gc-all-700-4b:39"
  "qwen3-1.7b-opd-bernoulli-all-700-4b:39"
  "qwen3-1.7b-opd-weighted-a0p5-700-4b:79"
  "qwen3-1.7b-opd-vanilla-highconf-200-s1234-diag:139"
  "qwen3-1.7b-opd-sure-a1-all-200-s1234:139"
)

if [[ -n "${TARGETS_OVERRIDE:-}" ]]; then
  read -r -a TARGETS <<< "$TARGETS_OVERRIDE"
else
  TARGETS=("${DEFAULT_TARGETS[@]}")
fi
ALLOW_MISSING_SOURCE="${ALLOW_MISSING_SOURCE:-0}"

export PYTHONUNBUFFERED=1
export ORIGIN_HF VOCAB_SIZE
export PYTHONPATH="$OPSA_ROOT/Megatron-LM:$SLIME_DIR:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"

[[ -f "$CONVERTER" ]] || { echo "ERROR: missing converter: $CONVERTER" >&2; exit 1; }
[[ -f "$ORIGIN_HF/config.json" ]] || { echo "ERROR: missing origin HF model: $ORIGIN_HF" >&2; exit 1; }
cd "$SLIME_DIR"

for target in "${TARGETS[@]}"; do
  run_name="${target%%:*}"
  step="${target##*:}"
  run_root="$OUTPUTS_ROOT/$run_name"
  printf -v source_dir '%s/iter_%07d' "$run_root" "$step"
  printf -v output_dir '%s/model_only_hf/step_%07d' "$run_root" "$step"
  manifest="$output_dir/conversion_record.json"

  if [[ ! -d "$source_dir" && -f "$manifest" ]]; then
    echo "Already converted and source removed: $run_name step $step"
    continue
  fi
  if [[ ! -f "$source_dir/.metadata" && "$ALLOW_MISSING_SOURCE" == "1" ]]; then
    echo "Source no longer exists and is assumed already pruned/model-only: $source_dir"
    continue
  fi
  [[ -f "$source_dir/.metadata" ]] || {
    echo "ERROR: missing source checkpoint: $source_dir" >&2
    exit 1
  }

  mkdir -p "$run_root/model_only_hf"
  if [[ ! -f "$output_dir/model.safetensors.index.json" ]]; then
    [[ ! -e "$output_dir" ]] || {
      echo "ERROR: incomplete output exists: $output_dir" >&2
      exit 1
    }
    temporary_dir="$run_root/model_only_hf/.step_$(printf '%07d' "$step").tmp-${SLURM_JOB_ID:-manual}"
    [[ ! -e "$temporary_dir" ]] || {
      echo "ERROR: temporary output exists: $temporary_dir" >&2
      exit 1
    }
    python3 "$CONVERTER" \
      --input-dir "$source_dir" \
      --output-dir "$temporary_dir" \
      --origin-hf-dir "$ORIGIN_HF" \
      --vocab-size "$VOCAB_SIZE" \
      --load-max-workers 1 \
      --save-max-workers 4
    mv "$temporary_dir" "$output_dir"
  fi

  RUN_NAME="$run_name" STEP="$step" SOURCE_DIR="$source_dir" OUTPUT_DIR="$output_dir" \
    python3 - <<'PY_VALIDATE'
import gc
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

run_name = os.environ["RUN_NAME"]
step = int(os.environ["STEP"])
source_dir = Path(os.environ["SOURCE_DIR"])
output_dir = Path(os.environ["OUTPUT_DIR"])
origin_hf = Path(os.environ["ORIGIN_HF"])
vocab_size = int(os.environ["VOCAB_SIZE"])

index_path = output_dir / "model.safetensors.index.json"
config_path = output_dir / "config.json"
if not index_path.is_file() or not config_path.is_file():
    raise RuntimeError(f"incomplete converted model: {output_dir}")
index = json.loads(index_path.read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (output_dir / name).is_file()]
if missing:
    raise RuntimeError(f"missing safetensor shards: {missing}")

tokenizer = AutoTokenizer.from_pretrained(origin_hf, trust_remote_code=True)
inputs = tokenizer("Check that one plus one equals", return_tensors="pt").to("cuda")
model = AutoModelForCausalLM.from_pretrained(
    output_dir,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
).to("cuda")
model.eval()
with torch.inference_mode():
    logits = model(**inputs).logits[:, -1, :].float()
if logits.shape[-1] != vocab_size or not torch.isfinite(logits).all():
    raise RuntimeError(f"invalid forward result: {tuple(logits.shape)}")

record = {
    "run_name": run_name,
    "step": step,
    "source_checkpoint": str(source_dir),
    "model_dir": str(output_dir),
    "format": "Hugging Face safetensors, model weights only",
    "optimizer_state_retained": False,
    "training_resumption_supported": False,
    "num_weight_keys": len(index["weight_map"]),
    "num_safetensor_shards": len(shards),
    "safetensor_bytes": sum((output_dir / name).stat().st_size for name in shards),
    "forward_logit_checksum": float(logits.sum().item()),
    "cuda_forward_valid": True,
}
temporary = output_dir / "conversion_record.json.tmp"
temporary.write_text(json.dumps(record, indent=2) + "\n")
temporary.replace(output_dir / "conversion_record.json")
print(json.dumps(record, indent=2), flush=True)

del model, logits
gc.collect()
torch.cuda.empty_cache()
PY_VALIDATE

  [[ -f "$manifest" ]] || {
    echo "ERROR: validation record missing; retaining source: $source_dir" >&2
    exit 1
  }

  # Destructive phase for this exact, independently validated checkpoint.
  rm -rf -- "$source_dir"

  if ! find "$run_root" -maxdepth 1 -type d -name 'iter_*' -print -quit | grep -q .; then
    if [[ -f "$run_root/latest_checkpointed_iteration.txt" ]]; then
      mv "$run_root/latest_checkpointed_iteration.txt" \
        "$run_root/latest_checkpointed_iteration.full_state_removed.txt"
    fi
    if [[ -f "$run_root/checkpoint_retention.json" ]]; then
      mv "$run_root/checkpoint_retention.json" \
        "$run_root/checkpoint_retention.full_state_removed.json"
    fi
  fi

  echo "STRIPPED: $run_name step $step"
  du -sh "$run_root" "$output_dir"
done

echo "ALL SELECTED CHECKPOINTS CONVERTED TO CUDA-VALIDATED MODEL-ONLY WEIGHTS"
