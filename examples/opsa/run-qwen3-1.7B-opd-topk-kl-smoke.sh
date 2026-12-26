#!/usr/bin/env bash
set -euo pipefail

# Three-update smoke run in the primary setting (Qwen3-4B-Instruct-2507 ->
# Qwen3-1.7B, non-thinking) for one OPD objective. Rollout/batch/length
# settings equal the main Bernoulli run so memory and step time are
# representative; evaluation and checkpoint saving are disabled.
# Records GPU memory every 5 s to $LOG_DIR/gpu-memory-<run>-<job>.csv.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="${TEACHER:-$HOME/opsa-models/Qwen3-4B-Instruct-2507}"

OPD_LOSS_TYPE="${OPD_LOSS_TYPE:?set OPD_LOSS_TYPE}"
RUN_NAME="${RUN_NAME:-opd-${OPD_LOSS_TYPE}-smoke3}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/smoke-qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"
GPU_LOG="$OPSA_ROOT/logs/gpu-memory-$RUN_NAME-${SLURM_JOB_ID:-manual}.csv"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }

export METHOD=opd
export OPD_LOSS_TYPE
export OPD_TOPK_K="${OPD_TOPK_K:-32}"
export OPD_TOKEN_FILTER=all
export OPD_KL_COEF=1.0
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME SAVE_DIR LOG_FILE
export NUM_ROLLOUT="${NUM_ROLLOUT:-3}"

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=12000
export MAX_TOKENS_PER_GPU=16384
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=1.0
export ROLLOUT_TOP_K=-1
export LEARNING_RATE=1e-6
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

export RUN_EVAL=0
export SAVE_CHECKPOINTS=0
export RETAIN_BEST_AND_LAST=0
export OPD_DIAGNOSTICS_INTERVAL=0

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader,nounits -l 5 >"$GPU_LOG" &
GPU_MONITOR_PID=$!
trap 'kill "$GPU_MONITOR_PID" 2>/dev/null || true' EXIT

bash "$RUNNER"

echo "SMOKE COMPLETE: $RUN_NAME"
echo "peak memory.used per GPU index (MiB):"
awk -F', ' '{ if ($3 > peak[$2]) peak[$2] = $3 } END { for (gpu in peak) print gpu, peak[gpu] }' "$GPU_LOG" | sort -n
