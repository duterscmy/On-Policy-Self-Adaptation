#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
SOURCE_DUMP="$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt"
RESULT_DIR="$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH="$OPSA_ROOT/Megatron-LM:$SLIME_DIR:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 scripts/analyze_vanilla_bernoulli_fixed_rollouts.py \
  --source "$SOURCE_DUMP" \
  --vanilla "$RESULT_DIR/fixed_base_scored_by_vanilla_step119.pt" \
  --bernoulli "$RESULT_DIR/fixed_base_scored_by_bernoulli_step39.pt" \
  --hf-checkpoint "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$RESULT_DIR/analysis"
