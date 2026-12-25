#!/usr/bin/env bash
set -euo pipefail

# TD-OPD (arXiv:2609.33455) validation in the primary Qwen3-1.7B ->
# Qwen3-4B-Instruct-2507 no-thinking setting:
#   1. unit tests (1 GPU)
#   2. parity smoke: TD attention path with nothing dropped (td_delta ~ 0)
#   3. TD smoke: rho=0.2, up to 8 spans, window 0
# The formal run is submitted separately after the smoke metrics are checked.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TEST_RUNNER="$SLIME_DIR/examples/opsa/run-opd-td-unit-tests.sh"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
mkdir -p "$OPSA_ROOT/logs"

test_job="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:40:00 \
  --job-name=td-unit --output="$OPSA_ROOT/logs/%x-%j.log" "$TEST_RUNNER")"

common="ALL,METHOD=opd,OPD_LOSS_TYPE=vanilla,OPD_TOKEN_FILTER=all,OPD_TRAJECTORY_DROPOUT_RATIO=0.2,NUM_ROLLOUT=2,ROLLOUT_BATCH_SIZE=8,N_SAMPLES=1,GLOBAL_BATCH_SIZE=8,MAX_RESPONSE_LEN=4096,MAX_TOKENS_PER_GPU=16384,RUN_EVAL=0,SAVE_CHECKPOINTS=0,RETAIN_BEST_AND_LAST=0,OPD_DIAGNOSTICS_INTERVAL=0,DISABLE_THINKING=1,SEED=1234,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.25,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200"

parity_job="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=01:30:00 \
  --dependency="afterok:$test_job" --job-name=td-parity --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="$common,SLIME_TD_DEBUG_EMPTY_SPANS=1,RUN_NAME=td-parity-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-td-parity-$test_job" \
  "$TRAIN_RUNNER")"

smoke_job="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=01:30:00 \
  --dependency="afterok:$test_job" --job-name=td-smoke --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="$common,RUN_NAME=td-smoke-$test_job,SAVE_DIR=$OPSA_ROOT/outputs/smoke-qwen3-1.7b-td-$test_job" \
  "$TRAIN_RUNNER")"

printf 'unit=%s parity=%s smoke=%s\n' "$test_job" "$parity_job" "$smoke_job"
