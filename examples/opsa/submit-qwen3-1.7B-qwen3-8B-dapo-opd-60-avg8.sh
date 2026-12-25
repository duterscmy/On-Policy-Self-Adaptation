#!/usr/bin/env bash
set -euo pipefail

# Three matched 60-step no-thinking OPD runs:
# Qwen3-1.7B -> Qwen3-8B-DAPO-iter449-disable-thinking.
# AIME24 Avg@8 is evaluated every 20 updates at a 32,768-token cap.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 35 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 35 GiB" >&2
  exit 1
fi

submit_method() {
  local short_name="$1"
  local loss_type="$2"
  local run_name="qwen3-8b-dapo-opd-${short_name}-60-s${SEED}-avg8"
  local save_dir="$OPSA_ROOT/outputs/qwen3-1.7b-$run_name"
  local job_id

  [[ ! -e "$save_dir" ]] || {
    echo "ERROR: refusing to overwrite or resume existing output: $save_dir" >&2
    return 1
  }

  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8d-${short_name}-60" --output="$OPSA_ROOT/logs/study-%x-%j.log" \
    --export="ALL,METHOD=opd,OPD_LOSS_TYPE=$loss_type,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$run_name,SAVE_DIR=$save_dir,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=60,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384,ROLLOUT_TEMPERATURE=1.0,ROLLOUT_TOP_P=1.0,ROLLOUT_TOP_K=-1,EVAL_MAX_RESPONSE_LEN=32768,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=8,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.20,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,LEARNING_RATE=1e-6,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
    "$RUNNER")"

  printf '%s training=%s save=%s\n' "$short_name" "$job_id" "$save_dir"
}

submit_method vanilla vanilla
submit_method geometry geometry_corrected
submit_method bernoulli bernoulli
