#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
DEPENDENCY_JOB="${DEPENDENCY_JOB:-4098249}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-4b-export-aligned-on-policy-json.sh"

mkdir -p "$OPSA_ROOT/logs"

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --dependency="afterok:$DEPENDENCY_JOB" \
  --job-name=q4b-json \
  --output="$OPSA_ROOT/logs/q4b-json-%j.log" \
  "$RUNNER")"

printf 'aligned-json=%s dependency=afterok:%s\n' "$job_id" "$DEPENDENCY_JOB"
