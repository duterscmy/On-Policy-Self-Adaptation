#!/usr/bin/env bash
set -euo pipefail

# Qwen3-1.7B -> Qwen3-4B-Instruct-2507, non-thinking balanced Bernoulli OPD.
# Validate the new objective, run a one-step end-to-end smoke, then train for
# 60 updates with AIME24 Avg@32 every 20 updates.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TEST_RUNNER="$SLIME_DIR/examples/opsa/run-opd-balanced-bernoulli-unit-tests.sh"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
BALANCE_ALPHA="${BALANCE_ALPHA:-0.5}"
BALANCE_BINS="${BALANCE_BINS:-10}"
BALANCE_MAX_WEIGHT="${BALANCE_MAX_WEIGHT:-5.0}"
# Keep enough headroom for the long Avg@32 evaluation.  The first run used
# the runner defaults (0.40/0.25) and OOMed in SGLang at the step-19 eval.
ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.20}"
OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.20}"
OPD_TEACHER_CHUNKED_PREFILL_SIZE="${OPD_TEACHER_CHUNKED_PREFILL_SIZE:-2048}"
OPD_TEACHER_DISABLE_CUDA_GRAPH="${OPD_TEACHER_DISABLE_CUDA_GRAPH:-1}"
OPD_TEACHER_START_TIMEOUT="${OPD_TEACHER_START_TIMEOUT:-1200}"
RUN_NAME="${RUN_NAME:-opd-balanced-bernoulli-a0.5-b10-w5-60-s${SEED}-avg32}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

for runner in "$TEST_RUNNER" "$TRAIN_RUNNER"; do
  [[ -x "$runner" ]] || { echo "ERROR: missing executable $runner" >&2; exit 1; }
done
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite or resume $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 20 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 20 GiB" >&2
  exit 1
fi

test_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --job-name=bb-unit \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  "$TEST_RUNNER")"

smoke_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
  --dependency="afterok:$test_job" \
  --job-name=bb-smoke \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=balanced_bernoulli,OPD_BALANCE_ALPHA=$BALANCE_ALPHA,OPD_BALANCE_BINS=$BALANCE_BINS,OPD_BALANCE_MAX_WEIGHT=$BALANCE_MAX_WEIGHT,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=opd-balanced-bernoulli-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-opd-balanced-bernoulli-$test_job,NUM_ROLLOUT=1,ROLLOUT_BATCH_SIZE=8,N_SAMPLES=1,GLOBAL_BATCH_SIZE=8,MAX_RESPONSE_LEN=4096,RUN_EVAL=0,SAVE_CHECKPOINTS=0,RETAIN_BEST_AND_LAST=0,OPD_DIAGNOSTICS_INTERVAL=1,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=$ROLLOUT_MEM_FRACTION,OPD_TEACHER_MEM_FRACTION=$OPD_TEACHER_MEM_FRACTION,OPD_TEACHER_CHUNKED_PREFILL_SIZE=$OPD_TEACHER_CHUNKED_PREFILL_SIZE,OPD_TEACHER_DISABLE_CUDA_GRAPH=$OPD_TEACHER_DISABLE_CUDA_GRAPH,OPD_TEACHER_START_TIMEOUT=$OPD_TEACHER_START_TIMEOUT" \
  "$TRAIN_RUNNER")"

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --dependency="afterok:$smoke_job" \
  --job-name=bb-a05-60 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=balanced_bernoulli,OPD_BALANCE_ALPHA=$BALANCE_ALPHA,OPD_BALANCE_BINS=$BALANCE_BINS,OPD_BALANCE_MAX_WEIGHT=$BALANCE_MAX_WEIGHT,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=60,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=12000,MAX_TOKENS_PER_GPU=16384,EVAL_MAX_RESPONSE_LEN=32768,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,LEARNING_RATE=1e-6,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=$ROLLOUT_MEM_FRACTION,OPD_TEACHER_MEM_FRACTION=$OPD_TEACHER_MEM_FRACTION,OPD_TEACHER_CHUNKED_PREFILL_SIZE=$OPD_TEACHER_CHUNKED_PREFILL_SIZE,OPD_TEACHER_DISABLE_CUDA_GRAPH=$OPD_TEACHER_DISABLE_CUDA_GRAPH,OPD_TEACHER_START_TIMEOUT=$OPD_TEACHER_START_TIMEOUT" \
  "$TRAIN_RUNNER")"

TRAIN_LOG="$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-$train_job.log"
printf 'unit-tests=%s log=%s\n' "$test_job" "$OPSA_ROOT/logs/bb-unit-$test_job.log"
printf 'one-step-smoke=%s dependency=afterok:%s log=%s\n' \
  "$smoke_job" "$test_job" "$OPSA_ROOT/logs/bb-smoke-$smoke_job.log"
printf 'training=%s dependency=afterok:%s log=%s\n' "$train_job" "$smoke_job" "$TRAIN_LOG"
printf 'save-dir=%s\n' "$SAVE_DIR"
