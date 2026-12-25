#!/usr/bin/env bash
set -euo pipefail

# Run the public PowerOPD alpha=5 recipe for one of the remaining validated
# student/teacher settings. Model-specific memory and thinking settings are
# inherited from each setting's established short-run configuration.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
RETENTION="$SLIME_DIR/scripts/retain_milestone_checkpoints.py"
: "${SETTING:?SETTING is required: qwen3-8b-rl, deepseek-7b, or skywork-7b}"

case "$SETTING" in
  qwen3-8b-rl)
    HF_CKPT="$OPSA_ROOT/models/Qwen3-1.7B"
    MCORE_CKPT="$OPSA_ROOT/models/Qwen3-1.7B_torch_dist"
    MODEL_ARGS_SCRIPT="scripts/models/qwen3-1.7B.sh"
    TEACHER="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"
    RUN_NAME="qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-paper-recipe-1500-s1234"
    DISABLE_THINKING=1
    ROLLOUT_MEM_FRACTION=0.20
    OPD_TEACHER_MEM_FRACTION=0.20
    OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
    OPD_TEACHER_DISABLE_CUDA_GRAPH=1
    ;;
  deepseek-7b)
    HF_CKPT="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B"
    MCORE_CKPT="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B_torch_dist"
    MODEL_ARGS_SCRIPT="scripts/models/deepseek-r1-distill-qwen-1.5B.sh"
    TEACHER="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B"
    RUN_NAME="deepseek-r1-distill-qwen1p5b-to-deepseek-r1-distill-qwen7b-poweropd-a5-paper-recipe-1500-s1234"
    DISABLE_THINKING=0
    ROLLOUT_MEM_FRACTION=0.30
    OPD_TEACHER_MEM_FRACTION=0.25
    OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
    OPD_TEACHER_DISABLE_CUDA_GRAPH=1
    ;;
  skywork-7b)
    HF_CKPT="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B"
    MCORE_CKPT="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B_torch_dist"
    MODEL_ARGS_SCRIPT="scripts/models/deepseek-r1-distill-qwen-1.5B.sh"
    TEACHER="$OPSA_ROOT/models/Skywork-OR1-Math-7B"
    RUN_NAME="deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-poweropd-a5-paper-recipe-1500-s1234"
    DISABLE_THINKING=0
    ROLLOUT_MEM_FRACTION=0.30
    OPD_TEACHER_MEM_FRACTION=0.25
    OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
    OPD_TEACHER_DISABLE_CUDA_GRAPH=1
    ;;
  *)
    echo "ERROR: unsupported SETTING=$SETTING" >&2
    exit 2
    ;;
esac

SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"
RETENTION_LOG="${RETENTION_LOG:-$OPSA_ROOT/logs/checkpoint-retention-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"
OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/$RUN_NAME-teacher-${SLURM_JOB_ID:-manual}.log}"

for file in "$RUNNER" "$RETENTION" "$SLIME_DIR/$MODEL_ARGS_SCRIPT"; do
  [[ -f "$file" ]] || { echo "ERROR: missing $file" >&2; exit 1; }
done
for path in "$HF_CKPT" "$MCORE_CKPT"; do
  [[ -e "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
if [[ -f "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] && \
   [[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "1499" ]]; then
  echo "ERROR: final checkpoint already exists in $SAVE_DIR" >&2
  exit 1
fi
mkdir -p "$SAVE_DIR" "$OPSA_ROOT/logs"

# Slime uses zero-based checkpoint directory names: completed updates
# 100/300/500/1000/1500 are iter_0000099/.../iter_0001499.
MILESTONE_ARGS=(
  --milestone-step 99
  --milestone-step 299
  --milestone-step 499
  --milestone-step 999
  --milestone-step 1499
  --final-step 1499
)

export METHOD=opd
export OPD_LOSS_TYPE=power_opd
export OPD_POWER_ALPHA=5
export OPD_TOKEN_FILTER=all
export OPD_KL_COEF=1
export OPD_TEACHER_MODEL="$TEACHER"
export OPD_TEACHER_LOG
export HF_CKPT MCORE_CKPT MODEL_ARGS_SCRIPT
export RUN_NAME SAVE_DIR LOG_FILE DISABLE_THINKING

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export NUM_ROLLOUT=1500
export ROLLOUT_BATCH_SIZE=32
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=32
export MAX_RESPONSE_LEN=1024
export MAX_TOKENS_PER_GPU=16384
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=0.95
export ROLLOUT_TOP_K=20

# Public PowerOPD optimization recipe.
export LEARNING_RATE=5e-7
export LR_WARMUP_FRACTION=0.05
export WEIGHT_DECAY=0.0
export ADAM_BETA1=0.9
export ADAM_BETA2=0.999
export CLIP_GRAD=1.0

export SAVE_INTERVAL=100
export SAVE_CHECKPOINTS=1
export NO_SAVE_OPTIM=0
export NO_LOAD_OPTIM=0
export RETAIN_BEST_AND_LAST=0
export RUN_EVAL=0
export OPD_DIAGNOSTICS_INTERVAL=100
export SEED=1234
export ROLLOUT_SEED=42

export ROLLOUT_MEM_FRACTION OPD_TEACHER_MEM_FRACTION
export OPD_TEACHER_CHUNKED_PREFILL_SIZE OPD_TEACHER_DISABLE_CUDA_GRAPH
export OPD_TEACHER_START_TIMEOUT=1200
export SGLANG_SERVER_CONCURRENCY=64

python3 "$RETENTION" \
  --save-dir "$SAVE_DIR" \
  "${MILESTONE_ARGS[@]}" \
  --watch \
  --poll-seconds 120 \
  >>"$RETENTION_LOG" 2>&1 &
RETENTION_PID=$!

stop_retention() {
  if kill -0 "$RETENTION_PID" 2>/dev/null; then
    kill "$RETENTION_PID" 2>/dev/null || true
    wait "$RETENTION_PID" 2>/dev/null || true
  fi
}
trap stop_retention EXIT INT TERM

set +e
bash "$RUNNER"
status=$?
set -e
stop_retention
trap - EXIT INT TERM

if (( status != 0 )); then
  echo "ERROR: training exited with status $status; preserving milestones and latest recovery checkpoint" >&2
  exit "$status"
fi

python3 "$RETENTION" \
  --save-dir "$SAVE_DIR" \
  "${MILESTONE_ARGS[@]}" \
  --finalize \
  >>"$RETENTION_LOG" 2>&1

echo "POWEROPD PAPER-RECIPE RUN COMPLETE: setting=$SETTING; retained only step 1500 with optimizer"
