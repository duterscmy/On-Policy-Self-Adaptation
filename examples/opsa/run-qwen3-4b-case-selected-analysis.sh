#!/usr/bin/env bash
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
cd "$SLIME_DIR"
python3 scripts/analyze_bernoulli_selected_cases.py \
  --scores "$RESULT_DIR/selected_scores" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$RESULT_DIR/mechanism"
