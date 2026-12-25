#!/usr/bin/env bash
set -euo pipefail

# Unit tests -> one-step 4-GPU smoke -> formal 200-step 4-GPU experiment.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TEST_RUNNER="$SLIME_DIR/examples/opsa/run-opd-hybrid-unit-tests.sh"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
FORMAL_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-hybrid-p0p5-200.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

RUN_NAME="${RUN_NAME:-opd-hybrid-p0p5-all-200-s1234-avg32}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

for runner in "$TEST_RUNNER" "$TRAIN_RUNNER" "$FORMAL_RUNNER"; do
  [[ -x "$runner" ]] || { echo "ERROR: missing executable $runner" >&2; exit 1; }
done
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: output already contains a checkpoint: $SAVE_DIR" >&2
  exit 1
}
mkdir -p "$OPSA_ROOT/logs" "$SAVE_DIR"

test_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --job-name=hybrid-unit \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  "$TEST_RUNNER")"

smoke_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
  --dependency="afterok:$test_job" \
  --job-name=hybrid-smoke \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=hybrid,OPD_HYBRID_THRESHOLD=0.5,OPD_TOKEN_FILTER=all,RUN_NAME=opd-hybrid-p0p5-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-opd-hybrid-p0p5-$test_job,NUM_ROLLOUT=1,ROLLOUT_BATCH_SIZE=8,N_SAMPLES=1,GLOBAL_BATCH_SIZE=8,MAX_RESPONSE_LEN=4096,RUN_EVAL=0,SAVE_CHECKPOINTS=0,RETAIN_BEST_AND_LAST=0,OPD_DIAGNOSTICS_INTERVAL=1,SEED=1234,ROLLOUT_SEED=42" \
  "$TRAIN_RUNNER")"

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --dependency="afterok:$smoke_job" \
  --job-name=hybrid-p05-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR" \
  "$FORMAL_RUNNER")"

printf 'unit-tests=%s log=%s\n' "$test_job" "$OPSA_ROOT/logs/hybrid-unit-$test_job.log"
printf 'one-step-smoke=%s dependency=afterok:%s log=%s\n' \
  "$smoke_job" "$test_job" "$OPSA_ROOT/logs/hybrid-smoke-$smoke_job.log"
printf 'training=%s dependency=afterok:%s slurm-log=%s\n' \
  "$train_job" "$smoke_job" "$OPSA_ROOT/logs/study-hybrid-p05-200-$train_job.log"
printf 'training-log=%s\n' "$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-$train_job.log"
printf 'save-dir=%s\n' "$SAVE_DIR"
