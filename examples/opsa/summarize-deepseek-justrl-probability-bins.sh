#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-justrl-base-probe-s1234}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 scripts/summarize_probability_binned_probe_stdlib.py \
  --probe-dir "$PROBE_DIR" \
  --student-label DeepSeek-R1-Distill-Qwen-1.5B \
  --teacher-label JustRL-DeepSeek-1.5B
