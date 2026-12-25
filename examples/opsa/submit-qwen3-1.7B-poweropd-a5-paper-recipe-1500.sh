#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a5-paper-recipe-1500.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUN_NAME="${RUN_NAME:-opd-poweropd-a5-paper-recipe-1500-s1234}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

if [[ -f "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] && \
   [[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "1499" ]]; then
  echo "ERROR: final checkpoint already exists in $SAVE_DIR" >&2
  exit 1
fi

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 180 )); then
  echo "ERROR: only ${available_gib} GiB free; require 180 GiB for optimizer milestones" >&2
  exit 1
fi

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" \
  -p "$PARTITION" \
  --nodes=1 \
  --gres=gpu:4 \
  --time=3-00:00:00 \
  --job-name=power5-paper1500 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR" \
  "$RUNNER")"

printf 'job=%s\n' "$job_id"
printf 'save=%s\n' "$SAVE_DIR"
printf 'slurm-log=%s\n' "$OPSA_ROOT/logs/power5-paper1500-$job_id.log"
