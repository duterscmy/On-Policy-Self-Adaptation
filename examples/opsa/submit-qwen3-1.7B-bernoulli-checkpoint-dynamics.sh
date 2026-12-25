#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-120-dynamics-s1234}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234}"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
PROBE_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-bernoulli-checkpoint-dynamics-probe.sh"
SUMMARY_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-bernoulli-checkpoint-dynamics-summary.sh"

mkdir -p "$OPSA_ROOT/logs" "$PROBE_DIR"

train_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=4 \
  --time="${TRAIN_TIME_LIMIT:-08:00:00}" \
  --job-name=bern-dynamics-train \
  --output="$OPSA_ROOT/logs/slurm-bernoulli-dynamics-train-%j.out" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=bernoulli,OPD_TOKEN_FILTER=all,RUN_NAME=opd-bernoulli-all-120-dynamics-s1234,SAVE_DIR=$CHECKPOINT_ROOT,NUM_ROLLOUT=120,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=1,EVAL_MAX_RESPONSE_LEN=12000,EVAL_TEMPERATURE=1.0,EVAL_TOP_P=1.0,EVAL_TOP_K=-1,RETAIN_BEST_AND_LAST=1,RETAIN_STEPS=19:39:79:119,OPD_DIAGNOSTICS_INTERVAL=20,SEED=1234,ROLLOUT_SEED=42" \
  "$TRAIN_RUNNER")"

probe_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=4 \
  --time="${PROBE_TIME_LIMIT:-06:00:00}" \
  --array="0-4%2" \
  --dependency="afterok:$train_job" \
  --job-name=bern-dynamics-probe \
  --output="$OPSA_ROOT/logs/slurm-bernoulli-dynamics-probe-%A_%a.out" \
  --export="ALL,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,PROBE_DIR=$PROBE_DIR" \
  "$PROBE_RUNNER")"

summary_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=1 \
  --time="00:30:00" \
  --dependency="afterok:$probe_job" \
  --job-name=bern-dynamics-summary \
  --output="$OPSA_ROOT/logs/slurm-bernoulli-dynamics-summary-%j.out" \
  --export="ALL,PROBE_DIR=$PROBE_DIR" \
  "$SUMMARY_RUNNER")"

echo "train=$train_job"
echo "probes=$probe_job"
echo "summary=$summary_job"
