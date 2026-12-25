#!/usr/bin/env bash
set -euo pipefail

# Submit one data-preparation job, followed by six independent four-GPU
# evaluation jobs. Bernoulli v3 is intentionally excluded.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PREP="$SLIME_DIR/examples/opsa/prepare-expanded-eval-data.sh"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-expanded-suite.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

for script in "$PREP" "$RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs"

prep_job="$({
  sbatch --parsable \
    -A "$ACCOUNT" \
    -p "$PARTITION" \
    --nodes=1 \
    --gres=gpu:1 \
    --time=00:30:00 \
    --job-name=prep-opsa-eval-data \
    --output="$OPSA_ROOT/logs/prepare-expanded-eval-data-%j.log" \
    "$PREP"
})"
echo "data preparation job=$prep_job"

submit_eval() {
  local run_id="$1"
  local model_kind="$2"
  local rollout_seed="$3"
  local checkpoint_root="${4:-}"
  local checkpoint_step="${5:-0}"
  local export_args="ALL,RUN_ID=$run_id,MODEL_KIND=$model_kind,ROLLOUT_SEED=$rollout_seed"
  if [[ "$model_kind" == "checkpoint" ]]; then
    export_args+=",CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$checkpoint_step"
  fi

  local job_id
  job_id="$({
    sbatch --parsable \
      -A "$ACCOUNT" \
      -p "$PARTITION" \
      --nodes=1 \
      --gres=gpu:4 \
      --time="$TIME_LIMIT" \
      --dependency="afterok:$prep_job" \
      --job-name="eval-${run_id}" \
      --output="$OPSA_ROOT/logs/expanded-eval-${run_id}-%j.log" \
      --export="$export_args" \
      "$RUNNER"
  })"
  printf '%s\t%s\trollout_seed=%s\tjob=%s\n' "$run_id" "$model_kind" "$rollout_seed" "$job_id"
}

submit_eval base-student-rseed42 base 42
submit_eval base-student-rseed43 base 43
submit_eval base-student-rseed44 base 44
submit_eval \
  opd-gc-all \
  checkpoint \
  42 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b" \
  39
submit_eval \
  opd-bernoulli-s1234 \
  checkpoint \
  42 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b" \
  39
submit_eval \
  opd-bernoulli-s5678 \
  checkpoint \
  42 \
  "$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-200-s5678" \
  39
