#!/usr/bin/env bash
set -euo pipefail

# Select the checkpoint retained as best by the training-time AIME24 metric,
# then reevaluate that checkpoint on AIME24 with 32 samples per prompt.

: "${RUN_ID:?RUN_ID is required}"
: "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"

SLIME_DIR="${SLIME_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/slime-upstream}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
RETENTION_FILE="$CHECKPOINT_ROOT/checkpoint_retention.json"

[[ -x "$EVAL_RUNNER" ]] || { echo "ERROR: missing evaluator: $EVAL_RUNNER" >&2; exit 1; }
[[ -f "$RETENTION_FILE" ]] || { echo "ERROR: missing retention metadata: $RETENTION_FILE" >&2; exit 1; }

CHECKPOINT_STEP="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["best_step"]))' "$RETENTION_FILE")"
BEST_AVG8="$(python3 -c 'import json,sys; print(float(json.load(open(sys.argv[1]))["best_score"]))' "$RETENTION_FILE")"
printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -d "$checkpoint_dir" ]] || { echo "ERROR: retained best checkpoint is missing: $checkpoint_dir" >&2; exit 1; }

echo "Selected by AIME24 Avg@8: run=$RUN_ID step=$CHECKPOINT_STEP score=$BEST_AVG8"
export CHECKPOINT_STEP
export BASE_MODEL=0
export EVAL_SUITE=aime24
export N_SAMPLES_PER_EVAL_PROMPT=32
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export DISABLE_THINKING=1
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.65}"
exec "$EVAL_RUNNER"
