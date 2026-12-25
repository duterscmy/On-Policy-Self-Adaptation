#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
EVAL="$SLIME_DIR/examples/opsa/eval-deepseek-r1-distill-best-checkpoint.sh"
OUTPUT_ROOT="$OPSA_ROOT/outputs"

[[ -x "$EVAL" ]] || { echo "ERROR: missing executable eval runner: $EVAL" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_eval() {
  local method="$1"
  local step="$2"
  local suite="$3"
  local samples="$4"
  local time_limit="$5"
  local checkpoint_root="$OUTPUT_ROOT/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-${method}-thinking-200-s1234-avg16"
  local run_id="skywork-or1-math7b-${method}-best-step${step}-eval32768"

  printf -v checkpoint_dir '%s/iter_%07d' "$checkpoint_root" "$step"
  [[ -d "$checkpoint_dir" ]] || {
    echo "ERROR: missing checkpoint: $checkpoint_dir" >&2
    exit 1
  }

  sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$time_limit" \
    --job-name="sky7-${method}-${suite}" \
    --output="$OPSA_ROOT/logs/skywork-${method}-best-step${step}-${suite}-eval32768-%j.log" \
    --export="ALL,RUN_ID=$run_id,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$step,EVAL_SUITE=$suite,N_SAMPLES_PER_EVAL_PROMPT=$samples,EVAL_MAX_RESPONSE_LEN=32768,DISABLE_THINKING=0,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=-1,ROLLOUT_SEED=42" \
    "$EVAL"
}

submit_method() {
  local method="$1"
  local step="$2"
  local base_job math_job
  base_job="$(submit_eval "$method" "$step" base32 32 08:00:00)"
  math_job="$(submit_eval "$method" "$step" math500 4 06:00:00)"
  printf '%s base32_avg32=%s math500_avg4=%s\n' "$method" "$base_job" "$math_job"
}

submit_method vanilla 159
submit_method geometry 179
submit_method bernoulli 199
submit_method balanced 199
submit_method sure 119
submit_method power-a5 159
