#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"

: "${RUN_ID:?RUN_ID is required}"
: "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"
: "${CHECKPOINT_STEP:?CHECKPOINT_STEP is required}"
: "${RESULT_DIR:?RESULT_DIR is required}"

printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -f "$checkpoint_dir/metadata.json" ]] || { echo "ERROR: incomplete checkpoint: $checkpoint_dir" >&2; exit 1; }
if [[ -f "$RESULT_DIR/summary.json" ]]; then
  echo "MBPP+ evaluation already complete: $RESULT_DIR/summary.json"
  exit 0
fi
mkdir -p "$RESULT_DIR/rollout_data"

export BASE_MODEL=0
export EVAL_SUITE=mbpp_plus
export N_SAMPLES_PER_EVAL_PROMPT=4
export EVAL_MAX_RESPONSE_LEN=32768
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export ROLLOUT_SEED=42
export DISABLE_THINKING=1
export SGLANG_DETERMINISTIC_INFERENCE=1
export ACTOR_GPUS=1
export ROLLOUT_GPUS=1
export ROLLOUT_MEM_FRACTION=0.72
export DEBUG_DUMP="$RESULT_DIR/rollout_data/{rollout_id}.pt"
export DEBUG_EVAL_CHECKPOINT_INTERVAL=32
export LOG_FILE="$RESULT_DIR/generation.log"

if [[ ! -f "$RESULT_DIR/rollout_data/eval_0.pt" ]]; then
  "$RUNNER"
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH="$OPSA_ROOT/Megatron-LM:$SLIME_DIR:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"

if [[ ! -f "$RESULT_DIR/raw-samples.jsonl" ]]; then
  python3 "$SLIME_DIR/scripts/export_mbpp_plus_rollout.py" \
    --rollout "$RESULT_DIR/rollout_data/eval_0.pt" \
    --output "$RESULT_DIR/raw-samples.jsonl" \
    --samples-per-task 4
fi

RESULT_DIR="$RESULT_DIR" RAW_SAMPLES="$RESULT_DIR/raw-samples.jsonl" \
  "$SLIME_DIR/examples/opsa/score-mbpp-plus-evalplus.sh"

echo "MBPP+ Megatron evaluation complete: $RUN_ID step=$CHECKPOINT_STEP"
