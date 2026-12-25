#!/usr/bin/env bash
set -euo pipefail

: "${METHOD:?METHOD is required}"
: "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"
: "${RESULT_DIR:?RESULT_DIR is required}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_truncated_eval_dump.py"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

TRACKER_FILE="$CHECKPOINT_ROOT/latest_checkpointed_iteration.txt"
[[ -f "$TRACKER_FILE" ]] || {
  echo "ERROR: missing checkpoint tracker $TRACKER_FILE" >&2
  exit 1
}
[[ "$(tr -d '[:space:]' < "$TRACKER_FILE")" == "39" ]] || {
  echo "ERROR: checkpoint tracker must select step 39: $TRACKER_FILE" >&2
  exit 1
}

mkdir -p "$RESULT_DIR/rollout_data"

export RUN_ID="qwen3-8b-dapo-${METHOD}-step39-truncation"
export CHECKPOINT_STEP=39
export BASE_MODEL=0
export EVAL_SUITE=aime24
export N_SAMPLES_PER_EVAL_PROMPT=8
export EVAL_MAX_RESPONSE_LEN=32768
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export DISABLE_THINKING=1
export SEED=1234
export ROLLOUT_SEED=42
export ROLLOUT_MEM_FRACTION=0.65
export DEBUG_DUMP="$RESULT_DIR/rollout_data/{rollout_id}.pt"
export DEBUG_EVAL_CHECKPOINT_INTERVAL="${DEBUG_EVAL_CHECKPOINT_INTERVAL:-8}"
export LOG_FILE="$OPSA_ROOT/logs/qwen3-8b-dapo-${METHOD}-step39-truncation-${SLURM_JOB_ID:-manual}.log"

"$EVAL_RUNNER"

python3 "$ANALYZER" \
  --dump "$RESULT_DIR/rollout_data/eval_0.pt" \
  --output-json "$RESULT_DIR/summary.json" \
  --output-md "$RESULT_DIR/summary.md" \
  --method "$METHOD" \
  --step 39 \
  --max-response-len 32768
