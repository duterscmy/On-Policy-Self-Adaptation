#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
export OUTPUT_DIR="${OUTPUT_DIR:-$SOURCE_ROOT/on_policy_output_similarity/aligned_json}"
export TOKENIZER="${TOKENIZER:-$OPSA_ROOT/models/Qwen3-1.7B}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 -m py_compile scripts/export_aligned_rollout_json.py
python3 scripts/export_aligned_rollout_json.py \
  --reference base \
  --source "base:$SOURCE_ROOT/base/rollout_data/eval_0.pt" \
  --source "teacher:$SOURCE_ROOT/teacher/rollout_data/eval_0.pt" \
  --source "vanilla:$SOURCE_ROOT/vanilla/rollout_data/eval_0.pt" \
  --source "geometry:$SOURCE_ROOT/geometry/rollout_data/eval_0.pt" \
  --source "bernoulli:$SOURCE_ROOT/bernoulli/rollout_data/eval_0.pt" \
  --source "sure:$SOURCE_ROOT/sure/rollout_data/eval_0.pt" \
  --source "power_update_matched:$SOURCE_ROOT/power_update_matched/rollout_data/eval_0.pt" \
  --tokenizer "$TOKENIZER" \
  --output-dir "$OUTPUT_DIR"

echo "ALIGNED JSON EXPORT COMPLETE: $OUTPUT_DIR"
