#!/usr/bin/env bash
set -euo pipefail

# Evaluate the AIME24-selected best checkpoints from the three Qwen3-1.7B ->
# Qwen3-8B-DAPO OPD runs.  Competition sets use 16 samples per prompt;
# MATH500 uses one sample.  All jobs use the 38,912-token evaluation cap.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_method() {
  local method="$1"
  local checkpoint_step="$2"
  local checkpoint_root="$3"
  local run_id="q8d-opd-${method}-best-step${checkpoint_step}-r38912"
  local common_export
  local suite_job
  local math_job

  printf -v checkpoint_dir '%s/iter_%07d' "$checkpoint_root" "$checkpoint_step"
  [[ -f "$checkpoint_dir/metadata.json" ]] || {
    echo "ERROR: incomplete checkpoint: $checkpoint_dir" >&2
    exit 1
  }

  common_export="ALL,RUN_ID=$run_id,BASE_MODEL=0,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$checkpoint_step,ACTOR_GPUS=2,ROLLOUT_GPUS=2,DISABLE_THINKING=1,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,SEED=1234,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.75"

  suite_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
    --job-name="q8d-${method}-p16" \
    --output="$OPSA_ROOT/logs/${run_id}-aime-amc-hmmt-pass16-%j.log" \
    --export="$common_export,EVAL_SUITE=base32,N_SAMPLES_PER_EVAL_PROMPT=16" \
    "$RUNNER")"

  math_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
    --job-name="q8d-${method}-m1" \
    --output="$OPSA_ROOT/logs/${run_id}-math500-at1-%j.log" \
    --export="$common_export,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=1" \
    "$RUNNER")"

  printf '%s step=%s pass16_job=%s math500_at1_job=%s\n' \
    "$method" "$checkpoint_step" "$suite_job" "$math_job"
}

submit_method \
  vanilla \
  59 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-vanilla-60-s1234-avg8"

submit_method \
  geometry \
  79 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-geometry-60-s1234-avg8"

submit_method \
  bernoulli \
  119 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-bernoulli-60-s1234-avg8"
