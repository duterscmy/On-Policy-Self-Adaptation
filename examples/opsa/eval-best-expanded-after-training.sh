#!/usr/bin/env bash
set -euo pipefail

# Select the AIME24 Avg@32 best retained checkpoint, then evaluate the four
# remaining benchmarks: AIME25/HMMT25/AMC23 Avg@32 and MATH500 Avg@4.

: "${RUN_ID:?RUN_ID is required}"
: "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT is required}"
: "${TRAIN_LOG:?TRAIN_LOG is required}"

SLIME_DIR="${SLIME_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/slime-upstream}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-expanded-suite.sh"

[[ -f "$TRAIN_LOG" ]] || { echo "ERROR: missing training log: $TRAIN_LOG" >&2; exit 1; }
[[ -x "$EVAL_RUNNER" ]] || { echo "ERROR: missing eval runner: $EVAL_RUNNER" >&2; exit 1; }

best_record="$({
  sed -n -E "s/.*eval ([0-9]+): \{'eval\/aime': ([0-9.]+).*/\2\t\1/p" "$TRAIN_LOG"
} | LC_ALL=C sort -t$'\t' -k1,1gr -k2,2nr | head -n 1)"
[[ -n "$best_record" ]] || { echo "ERROR: no AIME24 evaluations found in $TRAIN_LOG" >&2; exit 1; }

IFS=$'\t' read -r best_score CHECKPOINT_STEP <<< "$best_record"
printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -d "$checkpoint_dir" ]] || {
  echo "ERROR: best AIME24 checkpoint is not retained: $checkpoint_dir" >&2
  exit 1
}

echo "Selected AIME24 best checkpoint: run=$RUN_ID step=$CHECKPOINT_STEP score=$best_score"
export CHECKPOINT_STEP MODEL_KIND=checkpoint_full
exec "$EVAL_RUNNER"
