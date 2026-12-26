#!/usr/bin/env bash
set -euo pipefail

# Read every saved rollout dump under results/ and write small JSON summaries
# (accuracy, lengths, truncation, per-problem counts). Read-only with respect
# to the dumps. Runs on a compute node because it needs the research Python
# environment to unpickle the dumps; it does not use the GPU.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SLIME_DIR/experiment_log/extracted}"

export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python scripts/extract_eval_dump_summaries.py \
  --results-root "$OPSA_ROOT/results" \
  --data-root "$OPSA_ROOT/data" \
  --output-root "$OUTPUT_ROOT"
echo "EVAL DUMP SUMMARIES EXTRACTED"
