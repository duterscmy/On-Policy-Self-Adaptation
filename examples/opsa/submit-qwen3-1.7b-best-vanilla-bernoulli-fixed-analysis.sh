#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-06:00:00}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7b-best-vanilla-bernoulli-fixed-analysis.sh"

mkdir -p "$OPSA_ROOT/logs"
job_id="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=4 \
  --time="$TIME_LIMIT" \
  --job-name=q4b-v-b-fixed \
  --output="$OPSA_ROOT/logs/q4b-best-vanilla-bernoulli-fixed-%j.slurm.log" \
  "$RUNNER")"

echo "analysis=$job_id"
