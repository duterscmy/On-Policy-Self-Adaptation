#!/usr/bin/env bash
set -euo pipefail

# Submit MBPP+ @4 for 3 teacher settings x 6 objectives.  Each generation job
# immediately runs official EvalPlus v0.3.1 scoring inside Apptainer.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/mbpp-plus-k4-evalplus-v031}"
PREP="$SLIME_DIR/examples/opsa/prepare-mbpp-plus-eval.sh"
HF_RUNNER="$SLIME_DIR/examples/opsa/run-mbpp-plus-hf-eval.sh"
MEGATRON_RUNNER="$SLIME_DIR/examples/opsa/run-mbpp-plus-megatron-eval.sh"

for script in "$PREP" "$HF_RUNNER" "$MEGATRON_RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: missing executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs"

prep_job="${PREP_JOB_ID:-}"
if [[ -z "$prep_job" ]]; then
  prep_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 \
    --cpus-per-task=16 --mem=64G --time=02:00:00 \
    --job-name=mbpp-prep --output="$OPSA_ROOT/logs/%x-%j.log" \
    "$PREP")"
fi
echo "prep job=$prep_job"

submit_hf() {
  local setting="$1"
  local method="$2"
  local step="$3"
  local model_path="$4"
  local run_id="${setting}-${method}-step${step}"
  local result_dir="$RESULT_ROOT/$setting/$method"
  local job_id

  [[ -f "$model_path/config.json" ]] || { echo "ERROR: missing HF checkpoint: $model_path" >&2; exit 1; }
  [[ ! -e "$result_dir" ]] || { echo "ERROR: refusing to overwrite: $result_dir" >&2; exit 1; }
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 \
    --cpus-per-task=32 --mem=128G --time="$TIME_LIMIT" \
    --dependency="afterok:$prep_job" \
    --job-name="mb-${setting}-${method}" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="ALL,RUN_ID=$run_id,MODEL_PATH=$model_path,RESULT_DIR=$result_dir" \
    "$HF_RUNNER")"
  printf '%s\t%s\tstep=%s\tstorage=hf\tjob=%s\n' "$setting" "$method" "$step" "$job_id"
}

submit_megatron() {
  local setting="$1"
  local method="$2"
  local step="$3"
  local checkpoint_root="$4"
  local run_id="${setting}-${method}-step${step}"
  local result_dir="$RESULT_ROOT/$setting/$method"
  local checkpoint_dir
  local job_id

  printf -v checkpoint_dir '%s/iter_%07d' "$checkpoint_root" "$step"
  [[ -f "$checkpoint_dir/metadata.json" ]] || { echo "ERROR: incomplete checkpoint: $checkpoint_dir" >&2; exit 1; }
  [[ ! -e "$result_dir" ]] || { echo "ERROR: refusing to overwrite: $result_dir" >&2; exit 1; }
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:2 \
    --cpus-per-task=32 --mem=128G --time="$TIME_LIMIT" \
    --dependency="afterok:$prep_job" \
    --job-name="mb-${setting}-${method}" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="ALL,RUN_ID=$run_id,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$step,RESULT_DIR=$result_dir" \
    "$MEGATRON_RUNNER")"
  printf '%s\t%s\tstep=%s\tstorage=megatron\tjob=%s\n' "$setting" "$method" "$step" "$job_id"
}

# Qwen3-4B-Instruct-2507 teacher setting.
submit_hf q4 vanilla 119 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b/model_only_hf/step_0000119"
submit_hf q4 sure 139 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234/model_only_hf/step_0000139"
submit_hf q4 power 119 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8/model_only_hf/step_0000119"
submit_hf q4 geometry 39 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b/model_only_hf/step_0000039"
submit_hf q4 bernoulli 39 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b/model_only_hf/step_0000039"
submit_megatron q4 balanced 39 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-100-s1234-avg32"

# Official Qwen3-8B teacher setting.
submit_megatron q8 vanilla 19 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-vanilla-200-s1234-avg32"
submit_megatron q8 sure 59 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-sure-a1-100-s1234-avg8"
submit_megatron q8 power 59 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-poweropd-a5-update-matched-100-s1234-avg8"
submit_megatron q8 geometry 99 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-geometry-200-s1234-avg32"
submit_megatron q8 bernoulli 39 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-bernoulli-200-s1234-avg32"
submit_megatron q8 balanced 79 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-opd-balanced-bernoulli-a0.5-b10-w5-100-s1234-avg8"

# Qwen3-8B-DAPO teacher setting.
submit_megatron q8d vanilla 59 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-vanilla-60-s1234-avg8"
submit_megatron q8d sure 99 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-sure-a1-200-s1234-avg8"
submit_megatron q8d power 79 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-poweropd-a5-all-100-s1234-avg8"
submit_megatron q8d geometry 79 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-geometry-60-s1234-avg8"
submit_megatron q8d bernoulli 119 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-bernoulli-60-s1234-avg8"
submit_megatron q8d balanced 59 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-balanced-bernoulli-a0.5-b10-w5-200-s1234-avg8"

echo "Submitted 18 MBPP+ @4 evaluations under $RESULT_ROOT"
