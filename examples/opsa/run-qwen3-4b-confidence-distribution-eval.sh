#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"

: "${SLURM_ARRAY_TASK_ID:?This runner must be launched as a Slurm array task}"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    KEY=base
    BASE_MODEL=1
    CHECKPOINT_ROOT="$OPSA_ROOT/models/Qwen3-1.7B_torch_dist"
    CHECKPOINT_STEP=0
    ;;
  1)
    KEY=vanilla
    BASE_MODEL=0
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b"
    CHECKPOINT_STEP=119
    ;;
  2)
    KEY=geometry
    BASE_MODEL=0
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b"
    CHECKPOINT_STEP=39
    ;;
  3)
    KEY=bernoulli
    BASE_MODEL=0
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b"
    CHECKPOINT_STEP=39
    ;;
  4)
    KEY=sure
    BASE_MODEL=0
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234"
    CHECKPOINT_STEP=139
    ;;
  5)
    KEY=power_update_matched
    BASE_MODEL=0
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8"
    CHECKPOINT_STEP=119
    ;;
  *)
    echo "ERROR: unknown array index $SLURM_ARRAY_TASK_ID" >&2
    exit 2
    ;;
esac

DUMP="$RESULT_ROOT/$KEY/rollout_data/eval_0.pt"
mkdir -p "$(dirname "$DUMP")"
[[ ! -e "$DUMP" ]] || { echo "ERROR: refusing to overwrite $DUMP" >&2; exit 1; }

env \
  RUN_ID="confidence-distribution-$KEY" \
  BASE_MODEL="$BASE_MODEL" \
  CHECKPOINT_ROOT="$CHECKPOINT_ROOT" \
  CHECKPOINT_STEP="$CHECKPOINT_STEP" \
  EVAL_SUITE=aime24 \
  N_SAMPLES_PER_EVAL_PROMPT=4 \
  EVAL_MAX_RESPONSE_LEN=32768 \
  EVAL_TEMPERATURE=0.7 \
  EVAL_TOP_P=0.8 \
  EVAL_TOP_K=20 \
  ROLLOUT_SEED=42 \
  DISABLE_THINKING=1 \
  DEBUG_DUMP="$RESULT_ROOT/$KEY/rollout_data/{rollout_id}.pt" \
  DEBUG_EVAL_CHECKPOINT_INTERVAL=1 \
  bash "$EVAL_RUNNER"

echo "CONFIDENCE DISTRIBUTION EVAL COMPLETE: $KEY"
