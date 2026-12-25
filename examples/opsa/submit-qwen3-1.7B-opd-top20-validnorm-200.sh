#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-top20-validnorm-200.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

mkdir -p "$OPSA_ROOT/logs"

job_id="$(
  sbatch --parsable \
    -A "$ACCOUNT" \
    -p "$PARTITION" \
    --nodes=1 \
    --gres=gpu:4 \
    --time="$TIME_LIMIT" \
    --job-name=hc-top20-v \
    --output="$OPSA_ROOT/logs/top20-vanilla-%j.log" \
    "$RUNNER"
)"

echo "$job_id"
