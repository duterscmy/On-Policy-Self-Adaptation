#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/mbpp-plus-k4-evalplus-v031}"

python3 -m py_compile "$SLIME_DIR/scripts/summarize_mbpp_plus_all18.py"
python3 "$SLIME_DIR/scripts/summarize_mbpp_plus_all18.py" --result-root "$RESULT_ROOT"
