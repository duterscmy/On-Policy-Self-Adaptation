#!/usr/bin/env bash
set -euo pipefail

# Third standard Bernoulli OPD seed: 200 updates, AIME24 Avg@32 every 20
# updates, best+last checkpoint retention, then four remaining benchmarks.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-best-expanded-after-training.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

RUN_NAME="${RUN_NAME:-opd-bernoulli-all-200-s13579}"
RUN_ID="${RUN_ID:-opd-bernoulli-s13579}"
SEED="${SEED:-13579}"
ROLLOUT_SEED="${ROLLOUT_SEED:-44}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

[[ -x "$TRAIN_RUNNER" ]] || { echo "ERROR: missing $TRAIN_RUNNER" >&2; exit 1; }
[[ -x "$EVAL_RUNNER" ]] || { echo "ERROR: missing $EVAL_RUNNER" >&2; exit 1; }
if [[ -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]]; then
  echo "ERROR: output already contains a checkpoint: $SAVE_DIR" >&2
  exit 1
fi
mkdir -p "$OPSA_ROOT/logs" "$SAVE_DIR"

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" \
  -p "$PARTITION" \
  --nodes=1 \
  --gres=gpu:4 \
  --time=24:00:00 \
  --job-name=opd-bern-s13579 \
  --output="$OPSA_ROOT/logs/study-opd-bern-s13579-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=bernoulli,OPD_TOKEN_FILTER=all,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,NUM_ROLLOUT=200,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,OPD_DIAGNOSTICS_INTERVAL=20,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
  "$TRAIN_RUNNER")"

TRAIN_LOG="$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-$train_job.log"
eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" \
  -p "$PARTITION" \
  --nodes=1 \
  --gres=gpu:4 \
  --time=24:00:00 \
  --dependency="afterok:$train_job" \
  --job-name=eval-bern-s13579 \
  --output="$OPSA_ROOT/logs/expanded-eval-opd-bernoulli-s13579-%j.log" \
  --export="ALL,RUN_ID=$RUN_ID,CHECKPOINT_ROOT=$SAVE_DIR,TRAIN_LOG=$TRAIN_LOG,ROLLOUT_SEED=$ROLLOUT_SEED" \
  "$EVAL_RUNNER")"

echo "training=$train_job"
echo "best-checkpoint-expanded-eval=$eval_job"
echo "seed/rollout-seed=$SEED/$ROLLOUT_SEED"
echo "save-dir=$SAVE_DIR"
echo "train-log=$TRAIN_LOG"
