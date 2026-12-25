#!/usr/bin/env bash
set -euo pipefail

# Non-destructively export the AIME24-selected 4B-teacher Balanced Bernoulli
# step-39 checkpoint to Hugging Face safetensors. The source checkpoint is kept.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export ORIGIN_HF="$OPSA_ROOT/models/Qwen3-1.7B"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

RUN_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-100-s1234-avg32"
SOURCE="$RUN_ROOT/iter_0000039"
OUTPUT="$RUN_ROOT/model_only_hf/step_0000039"
CONVERTER="$SLIME_DIR/tools/convert_torch_dist_to_hf_parallel.py"

[[ -f "$SOURCE/.metadata" ]] || { echo "ERROR: missing source checkpoint: $SOURCE" >&2; exit 1; }
[[ -f "$ORIGIN_HF/config.json" ]] || { echo "ERROR: missing origin HF model: $ORIGIN_HF" >&2; exit 1; }
[[ -f "$CONVERTER" ]] || { echo "ERROR: missing converter: $CONVERTER" >&2; exit 1; }

if [[ -f "$OUTPUT/model.safetensors.index.json" && -f "$OUTPUT/config.json" ]]; then
  echo "HF export already complete: $OUTPUT"
  exit 0
fi
[[ ! -e "$OUTPUT" ]] || { echo "ERROR: incomplete output exists: $OUTPUT" >&2; exit 1; }

mkdir -p "$RUN_ROOT/model_only_hf"
TEMPORARY="$RUN_ROOT/model_only_hf/.step_0000039.tmp-${SLURM_JOB_ID:-manual}"
[[ ! -e "$TEMPORARY" ]] || { echo "ERROR: temporary output exists: $TEMPORARY" >&2; exit 1; }

cd "$SLIME_DIR"
python3 "$CONVERTER" \
  --input-dir "$SOURCE" \
  --output-dir "$TEMPORARY" \
  --origin-hf-dir "$ORIGIN_HF" \
  --vocab-size 151936 \
  --load-max-workers 1 \
  --save-max-workers 4

[[ -f "$TEMPORARY/model.safetensors.index.json" && -f "$TEMPORARY/config.json" ]] || {
  echo "ERROR: incomplete converted model retained for inspection: $TEMPORARY" >&2
  exit 1
}
mv "$TEMPORARY" "$OUTPUT"
echo "BALANCED BERNOULLI HF EXPORT COMPLETE: $OUTPUT"
