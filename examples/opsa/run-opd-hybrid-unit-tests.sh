#!/usr/bin/env bash
set -euo pipefail

# The opsa-slime environment is aarch64/GH200-only, so run these checks on a
# Slurm compute node even though the mathematical tests themselves are CPU-only.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"

export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python -m compileall -q \
  slime/backends/megatron_utils/opd.py \
  slime/backends/megatron_utils/loss.py \
  slime/backends/megatron_utils/actor.py \
  slime/utils/arguments.py \
  scripts/retain_best_checkpoint.py
pytest -q tests/test_opd_objectives.py tests/test_retain_best_checkpoint.py
git diff --check
