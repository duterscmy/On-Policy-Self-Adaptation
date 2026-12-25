#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
CALIBRATION="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-8B-poweropd-a5-update-match-calibration.sh"
TRAINING="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-8B-objective-100-avg8.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

[[ -x "$CALIBRATION" ]] || { echo "ERROR: missing executable: $CALIBRATION" >&2; exit 1; }
[[ -x "$TRAINING" ]] || { echo "ERROR: missing executable: $TRAINING" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing official Qwen3-8B teacher: $TEACHER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

for output in \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-sure-a1-100-s${SEED}-avg8" \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-poweropd-a5-update-matched-100-s${SEED}-avg8" \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-balanced-bernoulli-a0.5-b10-w5-100-s${SEED}-avg8"; do
  [[ ! -e "$output" ]] || { echo "ERROR: refusing to overwrite: $output" >&2; exit 1; }
done

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
(( available_gib >= 75 )) || { echo "ERROR: only ${available_gib} GiB free; require 75 GiB" >&2; exit 1; }

sure_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8b-sure-100 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,OBJECTIVE=sure,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" "$TRAINING")"

balanced_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8b-bal-100 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,OBJECTIVE=balanced,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" "$TRAINING")"

calibration_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=06:00:00 \
  --job-name=q8b-pw5-cal --output="$OPSA_ROOT/logs/study-%x-%j.log" "$CALIBRATION")"

power_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --dependency="afterok:$calibration_job" \
  --job-name=q8b-pw5m-100 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,OBJECTIVE=power_matched,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" "$TRAINING")"

printf 'sure=%s\nbalanced=%s\npower_calibration=%s\npower_update_matched=%s dependency=afterok:%s\n' \
  "$sure_job" "$balanced_job" "$calibration_job" "$power_job" "$calibration_job"
