#!/usr/bin/env bash
set -euo pipefail

# Calibrate and train update-matched PowerOPD alpha=500 with the 4B teacher.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
CALIBRATION="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a5-update-match-calibration.sh"
TRAINING="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-poweropd-a5-update-matched-200-avg8.sh"
POWER_ALPHA=500
CALIBRATION_DIR="$OPSA_ROOT/results/qwen3-1.7b-4b-poweropd-a500-update-match-s1234"
RUN_NAME="opd-poweropd-a500-update-matched-all-200-s1234-avg8"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

[[ -f "$CALIBRATION" && -f "$TRAINING" ]] || { echo "ERROR: missing run scripts" >&2; exit 1; }
[[ ! -e "$CALIBRATION_DIR" ]] || { echo "ERROR: refusing to overwrite $CALIBRATION_DIR" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

calibration_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=06:00:00 \
  --job-name=pw500-upmatch \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,POWER_ALPHA=$POWER_ALPHA,RESULT_DIR=$CALIBRATION_DIR,SGLANG_SERVER_CONCURRENCY=64" \
  "$CALIBRATION")"

training_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
  --dependency="afterok:$calibration_job" \
  --job-name=pw500-um-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,POWER_ALPHA=$POWER_ALPHA,CALIBRATION_DIR=$CALIBRATION_DIR,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,SGLANG_SERVER_CONCURRENCY=64" \
  "$TRAINING")"

printf 'power_alpha500_update_calibration=%s\n' "$calibration_job"
printf 'power_alpha500_update_matched_training=%s dependency=afterok:%s\n' \
  "$training_job" "$calibration_job"
printf 'save=%s\n' "$SAVE_DIR"
