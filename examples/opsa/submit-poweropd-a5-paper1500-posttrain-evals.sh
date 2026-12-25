#!/usr/bin/env bash
set -euo pipefail

# Evaluate the final PowerOPD paper-recipe checkpoint after each corresponding
# 1500-step training job succeeds.  Contest benchmarks use the setting-specific
# sampling budget; MATH500 follows the project-standard Avg@4 protocol.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
QWEN_EVAL="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
DEEPSEEK_EVAL="$SLIME_DIR/examples/opsa/eval-deepseek-r1-distill-best-checkpoint.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

Q8_TRAIN_JOB="${Q8_TRAIN_JOB:-4382837}"
DEEPSEEK_TRAIN_JOB="${DEEPSEEK_TRAIN_JOB:-4382838}"
SKYWORK_TRAIN_JOB="${SKYWORK_TRAIN_JOB:-4382839}"
CHECKPOINT_STEP=1499

[[ -x "$QWEN_EVAL" ]] || { echo "ERROR: missing executable $QWEN_EVAL" >&2; exit 1; }
[[ -x "$DEEPSEEK_EVAL" ]] || { echo "ERROR: missing executable $DEEPSEEK_EVAL" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

declare -a SUBMITTED_JOBS=()

submit_setting() {
  local setting="$1"
  local train_job="$2"
  local runner="$3"
  local checkpoint_root="$4"
  local result_root="$5"
  local contest_samples="$6"
  local max_response_len="$7"
  local disable_thinking="$8"
  local temperature="$9"
  local top_p="${10}"
  local top_k="${11}"
  local rollout_mem_fraction="${12}"

  [[ ! -e "$result_root" ]] || {
    echo "ERROR: refusing to overwrite existing result directory: $result_root" >&2
    exit 1
  }
  mkdir -p \
    "$result_root/aime-pair/rollout_data" \
    "$result_root/hmmt-amc-pair/rollout_data" \
    "$result_root/math500/rollout_data"

  local common_export
  common_export="ALL,BASE_MODEL=0,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$CHECKPOINT_STEP,ACTOR_GPUS=2,ROLLOUT_GPUS=2,EVAL_MAX_RESPONSE_LEN=$max_response_len,EVAL_TEMPERATURE=$temperature,EVAL_TOP_P=$top_p,EVAL_TOP_K=$top_k,SEED=1234,ROLLOUT_SEED=42,DISABLE_THINKING=$disable_thinking,ROLLOUT_MEM_FRACTION=$rollout_mem_fraction,DEBUG_EVAL_CHECKPOINT_INTERVAL=8"

  local aime_job hmmt_amc_job math_job
  aime_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
    --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
    --job-name="${setting}-a${contest_samples}" \
    --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=${setting}-paper1500-aime-pair,EVAL_SUITE=aime_pair,N_SAMPLES_PER_EVAL_PROMPT=$contest_samples,DEBUG_DUMP=$result_root/aime-pair/rollout_data/{rollout_id}.pt" \
    "$runner")"

  hmmt_amc_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
    --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
    --job-name="${setting}-ha${contest_samples}" \
    --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=${setting}-paper1500-hmmt-amc,EVAL_SUITE=hmmt_amc_pair,N_SAMPLES_PER_EVAL_PROMPT=$contest_samples,DEBUG_DUMP=$result_root/hmmt-amc-pair/rollout_data/{rollout_id}.pt" \
    "$runner")"

  math_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
    --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
    --job-name="${setting}-m4" \
    --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="$common_export,RUN_ID=${setting}-paper1500-math500,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=4,DEBUG_DUMP=$result_root/math500/rollout_data/{rollout_id}.pt" \
    "$runner")"

  SUBMITTED_JOBS+=("$aime_job" "$hmmt_amc_job" "$math_job")
  printf '%s train=%s max_len=%s contest_avg=%s: aime=%s hmmt_amc=%s math500_avg4=%s\n' \
    "$setting" "$train_job" "$max_response_len" "$contest_samples" \
    "$aime_job" "$hmmt_amc_job" "$math_job"
  printf '%s results=%s\n' "$setting" "$result_root"
}

submit_setting \
  q8rl-pw5-1500 \
  "$Q8_TRAIN_JOB" \
  "$QWEN_EVAL" \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-paper-recipe-1500-s1234" \
  "$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-paper1500-step1499-eval38912" \
  16 38912 1 0.7 0.8 20 0.75

submit_setting \
  ds7-pw5-1500 \
  "$DEEPSEEK_TRAIN_JOB" \
  "$DEEPSEEK_EVAL" \
  "$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-deepseek-r1-distill-qwen7b-poweropd-a5-paper-recipe-1500-s1234" \
  "$OPSA_ROOT/results/deepseek-r1-distill-qwen1p5b-to-deepseek-qwen7b-poweropd-a5-paper1500-step1499-eval32168" \
  32 32168 0 0.6 0.95 -1 0.65

submit_setting \
  sky7-pw5-1500 \
  "$SKYWORK_TRAIN_JOB" \
  "$DEEPSEEK_EVAL" \
  "$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-poweropd-a5-paper-recipe-1500-s1234" \
  "$OPSA_ROOT/results/deepseek-r1-distill-qwen1p5b-to-skywork7b-poweropd-a5-paper1500-step1499-eval32168" \
  32 32168 0 0.6 0.95 -1 0.65

printf 'submitted_jobs=%s\n' "${SUBMITTED_JOBS[*]}"
