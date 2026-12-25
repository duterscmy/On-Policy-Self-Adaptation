#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PREPARE="$SLIME_DIR/examples/opsa/prepare-qwen3-8B-teacher.sh"
TRAIN="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-8B-sure-100-avg32.sh"
MODEL_DIR="$OPSA_ROOT/models/Qwen3-8B"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-sure-a1-100-s1234-avg32"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$PREPARE" ]] || { echo "ERROR: missing prepare script: $PREPARE" >&2; exit 1; }
[[ -x "$TRAIN" ]] || { echo "ERROR: missing train script: $TRAIN" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite: $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

if [[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  prepare_job=""
  dependency=()
else
  prepare_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=04:00:00 \
    --job-name=q8b-prepare --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="ALL,MODEL_DIR=$MODEL_DIR" "$PREPARE")"
  dependency=(--dependency="afterok:$prepare_job")
fi

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  "${dependency[@]}" \
  --job-name=q8b-sure-100 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,SEED=1234,ROLLOUT_SEED=42,SAVE_DIR=$SAVE_DIR" "$TRAIN")"

printf 'teacher_prepare=%s\n' "${prepare_job:-already-present}"
printf 'sure_training=%s save=%s\n' "$train_job" "$SAVE_DIR"
