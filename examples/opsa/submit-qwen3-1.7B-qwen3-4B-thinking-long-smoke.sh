#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
PREP="$SLIME_DIR/examples/opsa/prepare-qwen3-4b-thinking-2507-teacher.sh"
SMOKE="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-4B-thinking-opd-long-smoke.sh"

mkdir -p "$OPSA_ROOT/logs"
prep_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=02:00:00 \
  --job-name=q4bt-prepare --output="$OPSA_ROOT/logs/%x-%j.log" "$PREP")"
smoke_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=04:00:00 \
  --dependency="afterok:$prep_job" \
  --job-name=q4bt-long-smoke --output="$OPSA_ROOT/logs/%x-%j.log" "$SMOKE")"

printf 'prepare=%s\nlong_smoke=%s (afterok:%s)\n' "$prep_job" "$smoke_job" "$prep_job"
