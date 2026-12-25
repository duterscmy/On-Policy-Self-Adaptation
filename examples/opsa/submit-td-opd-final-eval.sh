#!/usr/bin/env bash
set -euo pipefail

# Full evaluation of the AIME24-Avg@8-best retained checkpoint of a TD-OPD run,
# matching the primary protocol: AIME24/AIME25/HMMT25/AMC23 Avg@32 and
# MATH500 Avg@4, max response 32,168, T=0.7/top-p 0.8/top-k 20, no thinking.
# Usage: RUN_NAME=... TRAIN_JOB=<slurm id> submit-td-opd-final-eval.sh

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
: "${RUN_NAME:?RUN_NAME is required}"
: "${TRAIN_JOB:?TRAIN_JOB is required}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
TRAIN_LOG="${TRAIN_LOG:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-$TRAIN_JOB.log}"
EVAL_LEN="${EVAL_MAX_RESPONSE_LEN:-32168}"
common="ALL,RUN_ID=$RUN_NAME,CHECKPOINT_ROOT=$SAVE_DIR,TRAIN_LOG=$TRAIN_LOG,ROLLOUT_SEED=42,EVAL_MAX_RESPONSE_LEN=$EVAL_LEN,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,DISABLE_THINKING=1"

aime24="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --dependency="afterok:$TRAIN_JOB" --job-name=td-eval-aime24 \
  --output="$OPSA_ROOT/logs/final-eval-aime24-$RUN_NAME-%j.log" --export="$common" \
  "$SLIME_DIR/examples/opsa/eval-best-aime24-avg32-after-training.sh")"
rest="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=16:00:00 \
  --dependency="afterok:$TRAIN_JOB" --job-name=td-eval-rest \
  --output="$OPSA_ROOT/logs/final-eval-rest-$RUN_NAME-%j.log" --export="$common,MODEL_KIND=checkpoint_full" \
  "$SLIME_DIR/examples/opsa/eval-best-expanded-after-training.sh")"
printf 'eval-aime24=%s eval-rest=%s (after %s)\n' "$aime24" "$rest" "$TRAIN_JOB"
