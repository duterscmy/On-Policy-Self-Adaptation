#!/usr/bin/env bash
set -euo pipefail

# Long-horizon PowerOPD control on the project's established Qwen3 pair/data.
# Optimization and rollout hyperparameters follow the public PowerOPD recipe;
# the teacher remains Qwen3-4B-Instruct-2507 and training data remains DAPO-17K
# so the result is directly comparable to this project's main Qwen setting.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
RETENTION="$SLIME_DIR/scripts/retain_milestone_checkpoints.py"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
RUN_NAME="${RUN_NAME:-opd-poweropd-a5-paper-recipe-1500-s1234}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"
RETENTION_LOG="${RETENTION_LOG:-$OPSA_ROOT/logs/checkpoint-retention-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"

for file in "$RUNNER" "$RETENTION"; do
  [[ -f "$file" ]] || { echo "ERROR: missing $file" >&2; exit 1; }
done
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
mkdir -p "$SAVE_DIR" "$OPSA_ROOT/logs"

# Five optimizer-bearing milestones requested by the user. Slime numbers an
# update completed after step N as iter_(N-1).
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
export RUN_NAME SAVE_DIR LOG_FILE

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

# Public PowerOPD optimization recipe: constant 5e-7 LR after 5% warmup.
# The bundled TRL recipe inherits AdamW beta=(0.9, 0.999), weight_decay=0,
# and max_grad_norm=1; use their Megatron equivalents here.
export LEARNING_RATE=5e-7
export LR_WARMUP_FRACTION=0.05
export WEIGHT_DECAY=0.0
export ADAM_BETA1=0.9
export ADAM_BETA2=0.999
export CLIP_GRAD=1.0

# Saving is every 100 updates. The retention watcher keeps the requested
# milestones plus the latest complete recovery point. Evaluation is deferred
# so it cannot affect training and so the 1500-step run fits the allocation.
export SAVE_INTERVAL=100
export SAVE_CHECKPOINTS=1
export NO_SAVE_OPTIM=0
export NO_LOAD_OPTIM=0
export RETAIN_BEST_AND_LAST=0
export RUN_EVAL=0
export OPD_DIAGNOSTICS_INTERVAL=100
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

export ROLLOUT_MEM_FRACTION=0.4
export SGLANG_SERVER_CONCURRENCY=64
export OPD_TEACHER_MEM_FRACTION=0.25
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=4096
export OPD_TEACHER_DISABLE_CUDA_GRAPH=0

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

# Destructive cleanup is allowed only after the runner succeeds and the
# tracker proves that the final checkpoint was written completely.
python3 "$RETENTION" \
  --save-dir "$SAVE_DIR" \
  "${MILESTONE_ARGS[@]}" \
  --finalize \
  >>"$RETENTION_LOG" 2>&1

echo "POWEROPD PAPER-RECIPE RUN COMPLETE; RETAINED ONLY STEP 1500 WITH OPTIMIZER"
