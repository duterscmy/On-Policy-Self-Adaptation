#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-8B-dapo-balanced-bernoulli-200-avg8.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
RUN_NAME="qwen3-8b-dapo-opd-balanced-bernoulli-a0.5-b10-w5-200-s${SEED}-avg8"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite: $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 45 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 45 GiB" >&2
  exit 1
fi

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8d-bb-200 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR" \
  "$RUNNER")"

printf 'training=%s log=%s save=%s\n' \
  "$job_id" \
  "$OPSA_ROOT/logs/study-q8d-bb-200-$job_id.log" \
  "$SAVE_DIR"
