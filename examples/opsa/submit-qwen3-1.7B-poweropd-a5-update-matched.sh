#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
CALIBRATION="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a5-update-match-calibration.sh"
TRAINING="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a5-update-matched-200-avg8.sh"

[[ -f "$CALIBRATION" && -f "$TRAINING" ]] || { echo "ERROR: missing run scripts" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

calibration_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=06:00:00 \
  --job-name=pw5-upmatch \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  "$CALIBRATION")"

training_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --dependency="afterok:$calibration_job" \
  --job-name=pw5-um-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  "$TRAINING")"

printf 'power_update_calibration=%s\npower_update_matched_training=%s dependency=afterok:%s\n' \
  "$calibration_job" "$training_job" "$calibration_job"
