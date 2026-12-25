#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing evaluator: $RUNNER" >&2; exit 1; }

methods=(sure balanced power_matched)
roots=(
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-sure-a1-100-s1234-avg8"
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-balanced-bernoulli-a0.5-b10-w5-100-s1234-avg8"
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-poweropd-a5-update-matched-100-s1234-avg8"
)
steps=(59 79 59)
job_tags=(su59 ba79 pw59)

mkdir -p "$OPSA_ROOT/logs"

for index in "${!methods[@]}"; do
  method="${methods[$index]}"
  checkpoint_root="${roots[$index]}"
  checkpoint_step="${steps[$index]}"
  job_tag="${job_tags[$index]}"
  printf -v checkpoint_dir '%s/iter_%07d' "$checkpoint_root" "$checkpoint_step"
  result_root="$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-${method}-best-step${checkpoint_step}-eval32768"

  [[ -d "$checkpoint_dir" ]] || { echo "ERROR: missing checkpoint: $checkpoint_dir" >&2; exit 1; }
  [[ ! -e "$result_root" ]] || { echo "ERROR: refusing to overwrite: $result_root" >&2; exit 1; }

  mkdir -p \
    "$result_root/aime-pair/rollout_data" \
    "$result_root/hmmt-amc-pair/rollout_data" \
    "$result_root/math500/rollout_data"

  common_export="ALL,BASE_MODEL=0,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$checkpoint_step,EVAL_MAX_RESPONSE_LEN=32768,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_EVAL_CHECKPOINT_INTERVAL=8"

  aime_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8b-${job_tag}-a32" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=q8b-${method}-step${checkpoint_step}-aime-pair,EVAL_SUITE=aime_pair,N_SAMPLES_PER_EVAL_PROMPT=32,DEBUG_DUMP=$result_root/aime-pair/rollout_data/{rollout_id}.pt" \
    "$RUNNER")"

  hmmt_amc_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8b-${job_tag}-ha32" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=q8b-${method}-step${checkpoint_step}-hmmt-amc,EVAL_SUITE=hmmt_amc_pair,N_SAMPLES_PER_EVAL_PROMPT=32,DEBUG_DUMP=$result_root/hmmt-amc-pair/rollout_data/{rollout_id}.pt" \
    "$RUNNER")"

  math_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8b-${job_tag}-m4" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=q8b-${method}-step${checkpoint_step}-math500,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=4,DEBUG_DUMP=$result_root/math500/rollout_data/{rollout_id}.pt" \
    "$RUNNER")"

  printf '%s step=%s: aime_pair=%s hmmt_amc=%s math500=%s results=%s\n' \
    "$method" "$checkpoint_step" "$aime_job" "$hmmt_amc_job" "$math_job" "$result_root"
done
