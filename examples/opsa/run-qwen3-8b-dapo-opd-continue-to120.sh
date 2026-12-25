#!/usr/bin/env bash
set -euo pipefail

: "${METHOD_SHORT:?METHOD_SHORT must be vanilla, geometry, or bernoulli}"

TARGET_NUM_ROLLOUT="${TARGET_NUM_ROLLOUT:-120}"
[[ "$TARGET_NUM_ROLLOUT" =~ ^[0-9]+$ ]] || {
  echo "ERROR: TARGET_NUM_ROLLOUT must be an integer" >&2
  exit 2
}
(( TARGET_NUM_ROLLOUT > 60 )) || {
  echo "ERROR: TARGET_NUM_ROLLOUT must be greater than the completed 60 updates" >&2
  exit 2
}
TARGET_LAST_STEP="$((TARGET_NUM_ROLLOUT - 1))"
RESUME_STEP="${RESUME_STEP:-59}"
[[ "$RESUME_STEP" =~ ^[0-9]+$ ]] || {
  echo "ERROR: RESUME_STEP must be an integer" >&2
  exit 2
}
(( TARGET_LAST_STEP > RESUME_STEP )) || {
  echo "ERROR: target step $TARGET_LAST_STEP must be greater than resume step $RESUME_STEP" >&2
  exit 2
}
RETAIN_EXTRA_STEPS="${RETAIN_EXTRA_STEPS:-}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"

case "$METHOD_SHORT" in
  vanilla)
    LOSS_TYPE=vanilla
    ORIGINAL_JOB=3476171
    ;;
  geometry)
    LOSS_TYPE=geometry_corrected
    ORIGINAL_JOB=3476172
    ;;
  bernoulli)
    LOSS_TYPE=bernoulli
    ORIGINAL_JOB=3476173
    ;;
  *)
    echo "ERROR: unsupported METHOD_SHORT=$METHOD_SHORT" >&2
    exit 2
    ;;
esac

BASE_NAME="qwen3-1.7b-qwen3-8b-dapo-opd-${METHOD_SHORT}-60-s1234-avg8"
SAVE_DIR="$OPSA_ROOT/outputs/$BASE_NAME"
ORIGINAL_LOG="$OPSA_ROOT/logs/${BASE_NAME}-${ORIGINAL_JOB}.log"
HISTORY_LOG="${HISTORY_LOG:-$ORIGINAL_LOG}"
CONT_LOG="$OPSA_ROOT/logs/${BASE_NAME}-continue-to${TARGET_LAST_STEP}-${SLURM_JOB_ID:-manual}.log"
COMBINED_LOG="$OPSA_ROOT/logs/${BASE_NAME}-through${TARGET_LAST_STEP}-combined-${SLURM_JOB_ID:-manual}.log"

printf -v resume_dir '%s/iter_%07d' "$SAVE_DIR" "$RESUME_STEP"
[[ -d "$resume_dir" ]] || { echo "ERROR: missing $resume_dir" >&2; exit 1; }
[[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "$RESUME_STEP" ]] || {
  echo "ERROR: latest checkpoint is not step $RESUME_STEP: $SAVE_DIR" >&2
  exit 1
}
[[ -f "$ORIGINAL_LOG" ]] || { echo "ERROR: missing original log $ORIGINAL_LOG" >&2; exit 1; }
[[ -f "$HISTORY_LOG" ]] || { echo "ERROR: missing history log $HISTORY_LOG" >&2; exit 1; }

export METHOD=opd
export OPD_LOSS_TYPE="$LOSS_TYPE"
export OPD_TOKEN_FILTER=all
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME="qwen3-8b-dapo-opd-${METHOD_SHORT}-continue-to${TARGET_NUM_ROLLOUT}-s1234-avg8"
export SAVE_DIR
export LOG_FILE="$CONT_LOG"
export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export NUM_ROLLOUT="$TARGET_NUM_ROLLOUT"
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=8192
export MAX_TOKENS_PER_GPU=16384
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=1.0
export ROLLOUT_TOP_K=-1
export EVAL_MAX_RESPONSE_LEN=32768
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export EVAL_INTERVAL=20
export SAVE_INTERVAL=20
export N_SAMPLES_PER_EVAL_PROMPT=8
export RUN_EVAL=1
export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
export NO_LOAD_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export DISABLE_THINKING=1
export ROLLOUT_MEM_FRACTION=0.20
export OPD_TEACHER_MEM_FRACTION=0.20
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200
export LEARNING_RATE=1e-6
export SEED=1234
export ROLLOUT_SEED=42

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
cd "$SLIME_DIR"
python3 -m pytest -q tests/test_retain_best_checkpoint.py

"$RUNNER"

cat "$HISTORY_LOG" "$CONT_LOG" > "$COMBINED_LOG"
cd "$SLIME_DIR"
RETENTION_ARGS=()
for step in $RETAIN_EXTRA_STEPS; do
  [[ "$step" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid protected step: $step" >&2; exit 2; }
  RETENTION_ARGS+=(--keep-step "$step")
done
python3 scripts/retain_best_checkpoint.py \
  --save-dir "$SAVE_DIR" \
  --log-file "$COMBINED_LOG" \
  --metric eval/aime \
  "${RETENTION_ARGS[@]}" \
  --apply

echo "CONTINUATION FINISHED: $METHOD_SHORT through step $TARGET_LAST_STEP"
echo "Combined log: $COMBINED_LOG"
