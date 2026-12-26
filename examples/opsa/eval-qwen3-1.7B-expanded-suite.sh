#!/usr/bin/env bash
set -euo pipefail

# Evaluate one base or trained student condition with the requested sampling.
# Historical defaults remain AIME/AMC/HMMT Avg@32 and MATH500 Avg@4;
# callers can override both repeat counts without duplicating this wrapper.

SLIME_DIR="${SLIME_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"

: "${RUN_ID:?RUN_ID is required}"
: "${MODEL_KIND:?MODEL_KIND is required (base, checkpoint, or checkpoint_full)}"

EXPANDED_REPEAT="${EXPANDED_REPEAT:-32}"
MATH500_REPEAT="${MATH500_REPEAT:-4}"

[[ -x "$RUNNER" ]] || { echo "ERROR: runner is not executable: $RUNNER" >&2; exit 1; }

case "$MODEL_KIND" in
  base)
    export BASE_MODEL=1
    SUITE32=base32
    ;;
  checkpoint)
    export BASE_MODEL=0
    : "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"
    : "${CHECKPOINT_STEP:?CHECKPOINT_STEP is required}"
    SUITE32=amc23
    ;;
  checkpoint_full)
    export BASE_MODEL=0
    : "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"
    : "${CHECKPOINT_STEP:?CHECKPOINT_STEP is required}"
    SUITE32=remaining32
    ;;
  *)
    echo "ERROR: MODEL_KIND must be base, checkpoint, or checkpoint_full" >&2
    exit 1
    ;;
esac

echo "Starting Avg@${EXPANDED_REPEAT} suite for $RUN_ID (rollout seed $ROLLOUT_SEED)"
# Optional per-suite rollout dumps: the two runner calls share rollout ids, so
# each suite gets its own directory under DEBUG_DUMP_DIR.
dump_for() { [[ -z "${DEBUG_DUMP_DIR:-}" ]] || printf '%s/%s/{rollout_id}.pt' "$DEBUG_DUMP_DIR" "$1"; }
DEBUG_DUMP="$(dump_for "$SUITE32")" EVAL_SUITE="$SUITE32" N_SAMPLES_PER_EVAL_PROMPT="$EXPANDED_REPEAT" "$RUNNER"

echo "Starting MATH500 @${MATH500_REPEAT} suite for $RUN_ID (rollout seed $ROLLOUT_SEED)"
DEBUG_DUMP="$(dump_for math500)" EVAL_SUITE=math500 N_SAMPLES_PER_EVAL_PROMPT="$MATH500_REPEAT" "$RUNNER"

echo "EXPANDED SUITE FINISHED: $RUN_ID"
