#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 scripts/inspect_rollout_alignment.py \
  --source "base:$SOURCE_ROOT/base/rollout_data/eval_0.pt" \
  --source "teacher:$SOURCE_ROOT/teacher/rollout_data/eval_0.pt" \
  --count 4
