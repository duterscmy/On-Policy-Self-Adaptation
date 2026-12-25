#!/usr/bin/env bash
set -euo pipefail

# Resume the model-only Balanced Bernoulli checkpoint at step 39 and continue
# through step 99. The optimizer was intentionally omitted from the checkpoint,
# so it is reinitialized on load.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-60-s1234-avg32"
RESUME_STEP="${RESUME_STEP:-39}"
TARGET_NUM_ROLLOUT="${TARGET_NUM_ROLLOUT:-100}"
LOG_FILE="$OPSA_ROOT/logs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-continue-to99-s1234-avg32-${SLURM_JOB_ID:-manual}.log"

printf -v resume_dir '%s/iter_%07d' "$SAVE_DIR" "$RESUME_STEP"
[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
[[ -d "$resume_dir" ]] || { echo "ERROR: missing checkpoint: $resume_dir" >&2; exit 1; }
[[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "$RESUME_STEP" ]] || {
  echo "ERROR: latest checkpoint is not step $RESUME_STEP" >&2
  exit 1
}

export METHOD=opd
export OPD_LOSS_TYPE=balanced_bernoulli
export OPD_BALANCE_ALPHA=0.5
export OPD_BALANCE_BINS=10
export OPD_BALANCE_MAX_WEIGHT=5.0
export OPD_TOKEN_FILTER=all
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME=opd-balanced-bernoulli-a0.5-b10-w5-continue-to99-s1234-avg32
export SAVE_DIR LOG_FILE

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export NUM_ROLLOUT="$TARGET_NUM_ROLLOUT"
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=12000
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
export N_SAMPLES_PER_EVAL_PROMPT=32
export RUN_EVAL=1
export RETAIN_BEST_AND_LAST=1
export RETENTION_POLL_SECONDS=60

export NO_SAVE_OPTIM=1
export NO_LOAD_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export LEARNING_RATE=1e-6
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

export ROLLOUT_MEM_FRACTION=0.25
export OPD_TEACHER_MEM_FRACTION=0.20
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200

exec bash "$RUNNER"
