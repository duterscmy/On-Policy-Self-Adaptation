#!/usr/bin/env bash
set -euo pipefail

# Evaluate the untrained Qwen3-8B teacher in both no-thinking and native-thinking
# modes. AIME/AMC/HMMT use Avg@32; MATH500 uses Avg@4.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PREP="$SLIME_DIR/examples/opsa/prepare-qwen3-8B-eval.sh"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
HF_CKPT="$OPSA_ROOT/models/Qwen3-8B"
MCORE_CKPT="$OPSA_ROOT/models/Qwen3-8B_torch_dist"
MODEL_ARGS_SCRIPT="scripts/models/qwen3-8B.sh"

for script in "$PREP" "$RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs"

prep_job="$(
  sbatch --parsable \
    -A "$ACCOUNT" \
    -p "$PARTITION" \
    --nodes=1 \
    --gres=gpu:1 \
    --time=02:00:00 \
    --job-name=q8b-eval-convert \
    --output="$OPSA_ROOT/logs/qwen3-8b-eval-convert-%j.log" \
    "$PREP"
)"
echo "conversion job=$prep_job"

submit_eval() {
  local mode="$1"
  local disable_thinking="$2"
  local suite="$3"
  local samples="$4"
  local run_id="qwen3-8b-base-${mode}"
  local job_id

  job_id="$(
    sbatch --parsable \
      -A "$ACCOUNT" \
      -p "$PARTITION" \
      --nodes=1 \
      --gres=gpu:4 \
      --time="$TIME_LIMIT" \
      --dependency="afterok:$prep_job" \
      --job-name="q8b-${mode}-${suite}" \
      --output="$OPSA_ROOT/logs/qwen3-8b-base-${mode}-${suite}-%j.slurm.log" \
      --export="ALL,RUN_ID=$run_id,BASE_MODEL=1,HF_CKPT=$HF_CKPT,MCORE_CKPT=$MCORE_CKPT,MODEL_ARGS_SCRIPT=$MODEL_ARGS_SCRIPT,EVAL_SUITE=$suite,N_SAMPLES_PER_EVAL_PROMPT=$samples,DISABLE_THINKING=$disable_thinking,EVAL_MAX_RESPONSE_LEN=32768,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.65" \
      "$RUNNER"
  )"
  printf '%s\t%s\tAvg@%s\tjob=%s\n' "$mode" "$suite" "$samples" "$job_id"
}

for mode_spec in "nothink:1" "think:0"; do
  mode="${mode_spec%%:*}"
  disable_thinking="${mode_spec##*:}"
  submit_eval "$mode" "$disable_thinking" aime24 32
  submit_eval "$mode" "$disable_thinking" ood 32
  submit_eval "$mode" "$disable_thinking" amc23 32
  submit_eval "$mode" "$disable_thinking" math500 4
done
