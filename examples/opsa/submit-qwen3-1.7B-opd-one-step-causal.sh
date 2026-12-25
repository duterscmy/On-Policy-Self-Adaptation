#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
REQUESTED_GPUS="${REQUESTED_GPUS:-4}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-one-step-causal.sh"

mkdir -p "$OPSA_ROOT/logs"
job_id="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus="$REQUESTED_GPUS" \
  --time="$TIME_LIMIT" \
  --job-name=opd-1step-causal \
  --output="$OPSA_ROOT/logs/slurm-opd-one-step-causal-%j.out" \
  "$RUNNER")"
echo "one_step_causal=$job_id"
