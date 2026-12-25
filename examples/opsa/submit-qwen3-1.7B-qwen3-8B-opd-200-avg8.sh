#!/usr/bin/env bash
set -euo pipefail

# Qwen3-1.7B student -> Qwen3-8B teacher, no-thinking comparison.
# Submit three independent four-GPU runs.  AIME24 Average@8 is evaluated every
# 20 updates and selects the retained best checkpoint.  Checkpoints omit the
# optimizer because the project filesystem cannot hold best+last optimizer
# states for all three runs; model weights remain usable for evaluation.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
AVG32_RUNNER="$SLIME_DIR/examples/opsa/eval-best-aime24-avg32-after-training.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
[[ -x "$AVG32_RUNNER" ]] || { echo "ERROR: missing executable evaluator: $AVG32_RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing Qwen3-8B teacher: $TEACHER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 30 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 30 GiB for three model-only best+last runs" >&2
  exit 1
fi

submit_method() {
  local short_name="$1"
  local loss_type="$2"
  local run_name="qwen3-8b-opd-${short_name}-200-s${SEED}-avg8"
  local save_dir="$OPSA_ROOT/outputs/qwen3-1.7b-${run_name}"
  local job_id
  local eval_job_id

  if [[ -e "$save_dir" ]]; then
    echo "ERROR: refusing to overwrite or resume existing output: $save_dir" >&2
    return 1
  fi

  job_id="$(
    sbatch --parsable \
      -A "$ACCOUNT" \
      -p "$PARTITION" \
      --nodes=1 \
      --gres=gpu:4 \
      --time="$TIME_LIMIT" \
      --job-name="q8b-${short_name}" \
      --output="$OPSA_ROOT/logs/study-%x-%j.log" \
      --export="ALL,METHOD=opd,OPD_LOSS_TYPE=$loss_type,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$run_name,SAVE_DIR=$save_dir,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=200,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384,EVAL_MAX_RESPONSE_LEN=32768,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=8,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.20,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
      "$RUNNER"
  )"
  eval_job_id="$(
    sbatch --parsable \
      -A "$ACCOUNT" \
      -p "$PARTITION" \
      --nodes=1 \
      --gres=gpu:4 \
      --time=04:00:00 \
      --dependency="afterok:$job_id" \
      --job-name="q8b-${short_name}-k32" \
      --output="$OPSA_ROOT/logs/eval-%x-%j.log" \
      --export="ALL,RUN_ID=$run_name,CHECKPOINT_ROOT=$save_dir,ROLLOUT_SEED=$ROLLOUT_SEED" \
      "$AVG32_RUNNER"
  )"
  printf '%s training=%s avg32=%s save=%s\n' "$short_name" "$job_id" "$eval_job_id" "$save_dir"
}

submit_method vanilla vanilla
submit_method geometry geometry_corrected
submit_method bernoulli bernoulli
