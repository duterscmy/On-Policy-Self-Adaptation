#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-8b-dapo-opd-continue-to120.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

for method in vanilla geometry bernoulli; do
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8d-${method}-to120" \
    --output="$OPSA_ROOT/logs/study-q8d-${method}-to120-%j.log" \
    --export="ALL,METHOD_SHORT=$method" \
    "$RUNNER")"
  printf '%s continuation=%s\n' "$method" "$job_id"
done
