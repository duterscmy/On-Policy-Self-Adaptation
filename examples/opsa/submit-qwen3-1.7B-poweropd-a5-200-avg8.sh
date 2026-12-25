#!/usr/bin/env bash
set -euo pipefail

# Official-repository default PowerOPD alpha=5: validate the objective, run a
# one-step 4-GPU smoke, then train Qwen3-1.7B from Qwen3-4B-Instruct-2507 for
# 200 steps with AIME24 Avg@8 checkpoint selection.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TEST_RUNNER="$SLIME_DIR/examples/opsa/run-opd-poweropd-unit-tests.sh"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
FORMAL_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a1-200-avg8.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
POWER_ALPHA=5
RUN_NAME="${RUN_NAME:-opd-poweropd-a5-all-200-s1234-avg8}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

for runner in "$TEST_RUNNER" "$TRAIN_RUNNER" "$FORMAL_RUNNER"; do
  [[ -x "$runner" ]] || { echo "ERROR: missing executable $runner" >&2; exit 1; }
done
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 55 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 55 GiB for safe checkpoint retention" >&2
  exit 1
fi

test_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --job-name=power5-unit \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  "$TEST_RUNNER")"

smoke_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
  --dependency="afterok:$test_job" \
  --job-name=power5-smoke \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=power_opd,OPD_POWER_ALPHA=$POWER_ALPHA,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=opd-poweropd-a5-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-opd-poweropd-a5-$test_job,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=1,ROLLOUT_BATCH_SIZE=8,N_SAMPLES=1,GLOBAL_BATCH_SIZE=8,MAX_RESPONSE_LEN=4096,MAX_TOKENS_PER_GPU=8192,RUN_EVAL=0,SAVE_CHECKPOINTS=0,RETAIN_BEST_AND_LAST=0,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=1,LEARNING_RATE=1e-6,SEED=1234,ROLLOUT_SEED=42,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.4,OPD_TEACHER_MEM_FRACTION=0.25,OPD_TEACHER_CHUNKED_PREFILL_SIZE=4096,OPD_TEACHER_DISABLE_CUDA_GRAPH=0" \
  "$TRAIN_RUNNER")"

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --dependency="afterok:$smoke_job" \
  --job-name=power5-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,POWER_ALPHA=$POWER_ALPHA,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR" \
  "$FORMAL_RUNNER")"

printf 'unit-tests=%s log=%s\n' "$test_job" "$OPSA_ROOT/logs/power5-unit-$test_job.log"
printf 'one-step-smoke=%s dependency=afterok:%s log=%s\n' \
  "$smoke_job" "$test_job" "$OPSA_ROOT/logs/power5-smoke-$smoke_job.log"
printf 'training=%s dependency=afterok:%s log=%s\n' \
  "$train_job" "$smoke_job" "$OPSA_ROOT/logs/study-power5-200-$train_job.log"
printf 'save-dir=%s\n' "$SAVE_DIR"

