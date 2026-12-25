#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
OUTPUT_DIR="${OUTPUT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis}"

export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
cd "$SLIME_DIR"
python3 scripts/extract_bernoulli_case_candidates.py \
  --base "$SOURCE_ROOT/base/rollout_data/eval_0.pt" \
  --vanilla "$SOURCE_ROOT/vanilla/rollout_data/eval_0.pt" \
  --bernoulli "$SOURCE_ROOT/bernoulli/rollout_data/eval_0.pt" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$OUTPUT_DIR"
