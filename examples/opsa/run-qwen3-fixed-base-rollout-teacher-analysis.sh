#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal}"
export SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/base/rollout_data/eval_0.pt}"
export TOKENIZER="${TOKENIZER:-$OPSA_ROOT/models/Qwen3-1.7B}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1

cd "$SLIME_DIR"
python3 -m py_compile scripts/analyze_teacher_dependent_opd_signal.py
python3 scripts/analyze_teacher_dependent_opd_signal.py \
  --source-dump "$SOURCE_DUMP" \
  --teacher-4b-scores "$RESULT_DIR/teacher4b_scores.pt" \
  --teacher-8b-rl-scores "$RESULT_DIR/teacher8b_rl_scores.pt" \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RESULT_DIR/analysis"

echo "TEACHER SIGNAL ANALYSIS COMPLETE: $RESULT_DIR/analysis"

