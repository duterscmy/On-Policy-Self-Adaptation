#!/usr/bin/env bash
set -euo pipefail

# Validate and run SuRe (arXiv:2608.25643) in the established Qwen3-1.7B ->
# Qwen3-4B-Instruct-2507 no-thinking setting. The formal run changes only the
# OPD loss relative to the matched seed-1234 baselines.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TEST_RUNNER="$SLIME_DIR/examples/opsa/run-opd-sure-unit-tests.sh"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-best-expanded-after-training.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

RUN_NAME="${RUN_NAME:-opd-sure-a1-all-200-s1234}"
RUN_ID="${RUN_ID:-opd-sure-a1-s1234}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

for runner in "$TEST_RUNNER" "$TRAIN_RUNNER" "$EVAL_RUNNER"; do
  [[ -x "$runner" ]] || { echo "ERROR: missing executable $runner" >&2; exit 1; }
done
if [[ -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]]; then
  echo "ERROR: output already contains a checkpoint: $SAVE_DIR" >&2
  exit 1
fi
mkdir -p "$OPSA_ROOT/logs" "$SAVE_DIR"

test_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --job-name=sure-unit \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  "$TEST_RUNNER")"

smoke_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
  --dependency="afterok:$test_job" \
  --job-name=sure-smoke \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=sure,OPD_SURE_ALPHA=1.0,OPD_TOKEN_FILTER=all,RUN_NAME=opd-sure-a1-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-opd-sure-a1-$test_job,NUM_ROLLOUT=1,ROLLOUT_BATCH_SIZE=8,N_SAMPLES=1,GLOBAL_BATCH_SIZE=8,MAX_RESPONSE_LEN=4096,RUN_EVAL=0,SAVE_CHECKPOINTS=0,RETAIN_BEST_AND_LAST=0,OPD_DIAGNOSTICS_INTERVAL=1,SEED=1234,ROLLOUT_SEED=42" \
  "$TRAIN_RUNNER")"

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
  --dependency="afterok:$smoke_job" \
  --job-name=sure-a1-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=sure,OPD_SURE_ALPHA=1.0,OPD_TOKEN_FILTER=all,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,NUM_ROLLOUT=200,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=12000,EVAL_MAX_RESPONSE_LEN=32768,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,OPD_DIAGNOSTICS_INTERVAL=20,LEARNING_RATE=1e-6,SEED=1234,ROLLOUT_SEED=42,DISABLE_THINKING=1" \
  "$TRAIN_RUNNER")"

TRAIN_LOG="$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-$train_job.log"
eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
  --dependency="afterok:$train_job" \
  --job-name=eval-sure-a1 \
  --output="$OPSA_ROOT/logs/expanded-eval-sure-a1-%j.log" \
  --export="ALL,RUN_ID=$RUN_ID,CHECKPOINT_ROOT=$SAVE_DIR,TRAIN_LOG=$TRAIN_LOG,ROLLOUT_SEED=42" \
  "$EVAL_RUNNER")"

printf 'unit-tests=%s log=%s\n' "$test_job" "$OPSA_ROOT/logs/sure-unit-$test_job.log"
printf 'one-step-smoke=%s dependency=afterok:%s log=%s\n' \
  "$smoke_job" "$test_job" "$OPSA_ROOT/logs/sure-smoke-$smoke_job.log"
printf 'training=%s dependency=afterok:%s log=%s\n' "$train_job" "$smoke_job" "$TRAIN_LOG"
printf 'best-checkpoint-expanded-eval=%s dependency=afterok:%s\n' "$eval_job" "$train_job"
printf 'save-dir=%s\n' "$SAVE_DIR"

