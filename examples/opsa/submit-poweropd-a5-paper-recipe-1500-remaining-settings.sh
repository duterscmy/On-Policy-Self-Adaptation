#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-poweropd-a5-paper-recipe-1500-setting.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

declare -A SAVE_DIRS=(
  [qwen3-8b-rl]="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-paper-recipe-1500-s1234"
  [deepseek-7b]="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-deepseek-r1-distill-qwen7b-poweropd-a5-paper-recipe-1500-s1234"
  [skywork-7b]="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-poweropd-a5-paper-recipe-1500-s1234"
)
for setting in qwen3-8b-rl deepseek-7b skywork-7b; do
  save_dir="${SAVE_DIRS[$setting]}"
  if [[ -f "$save_dir/latest_checkpointed_iteration.txt" ]]; then
    echo "ERROR: checkpoint tracker already exists: $save_dir" >&2
    exit 1
  fi
done

# A single run can temporarily retain five optimizer-bearing milestones.
# Serialize the three settings so only one such peak exists at a time.
available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 180 )); then
  echo "ERROR: only ${available_gib} GiB free; require 180 GiB before starting the serialized chain" >&2
  exit 1
fi

qwen_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=3-00:00:00 \
  --job-name=pw5-q8rl-1500 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,SETTING=qwen3-8b-rl" \
  "$RUNNER")"

deepseek_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=3-00:00:00 \
  --dependency="afterok:$qwen_job" \
  --job-name=pw5-ds7-1500 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,SETTING=deepseek-7b" \
  "$RUNNER")"

skywork_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=3-00:00:00 \
  --dependency="afterok:$deepseek_job" \
  --job-name=pw5-sky7-1500 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,SETTING=skywork-7b" \
  "$RUNNER")"

printf 'qwen3_8b_rl=%s\n' "$qwen_job"
printf 'deepseek_7b=%s dependency=afterok:%s\n' "$deepseek_job" "$qwen_job"
printf 'skywork_7b=%s dependency=afterok:%s\n' "$skywork_job" "$deepseek_job"
