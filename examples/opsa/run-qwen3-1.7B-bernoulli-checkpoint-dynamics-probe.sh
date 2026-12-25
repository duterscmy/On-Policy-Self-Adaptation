#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-120-dynamics-s1234}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234}"
TARGETS=(base step19 step39 step79 step119)

: "${SLURM_ARRAY_TASK_ID:?This runner must be launched as a Slurm array task}"
(( SLURM_ARRAY_TASK_ID >= 0 && SLURM_ARRAY_TASK_ID < ${#TARGETS[@]} )) || {
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID is outside 0..$((${#TARGETS[@]} - 1))" >&2
  exit 2
}
target="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

env \
  PROBE_TARGET="$target" \
  CHECKPOINT_ROOT="$CHECKPOINT_ROOT" \
  PROBE_DIR="$PROBE_DIR" \
  N_SAMPLES_PER_EVAL_PROMPT=1 \
  EVAL_MAX_RESPONSE_LEN=12000 \
  EVAL_TEMPERATURE=1.0 \
  EVAL_TOP_P=1.0 \
  EVAL_TOP_K=-1 \
  OPD_FIXED_PROBE_TOPK=5 \
  OPD_FIXED_PROBE_CONCURRENCY=2 \
  bash "$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-fixed-probe.sh"

echo "DYNAMICS PROBE FINISHED: $target"
