#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis}"
SCORE_DIR="${SCORE_DIR:-$RESULT_DIR/closed_loop_scores}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$RESULT_DIR/closed_loop}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$SLIME_DIR"
python3 scripts/analyze_bernoulli_closed_loop_case.py \
  --scores "$SCORE_DIR" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$ANALYSIS_DIR"
