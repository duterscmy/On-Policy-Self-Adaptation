#!/usr/bin/env bash
set -euo pipefail

# Qwen3-1.7B student -> Qwen3-8B teacher, no-thinking Bernoulli OPD.
# This short ablation changes only the baseline learning rate (1e-6 -> 5e-6)
# and training horizon (60 updates). AIME24 Avg@32 is evaluated every 20 steps.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
RUN_NAME="qwen3-8b-opd-bernoulli-lr5x-60-s${SEED}-avg32"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing Qwen3-8B teacher: $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite or resume: $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 12 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 12 GiB" >&2
  exit 1
fi

job_id="$(
  sbatch --parsable \
    -A "$ACCOUNT" \
    -p "$PARTITION" \
    --nodes=1 \
    --gres=gpu:4 \
    --time="$TIME_LIMIT" \
    --job-name="q8b32-bern-lr5x" \
    --output="$OPSA_ROOT/logs/study-%x-%j.log" \
    --export="ALL,METHOD=opd,OPD_LOSS_TYPE=bernoulli,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=60,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384,EVAL_MAX_RESPONSE_LEN=32768,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.20,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,LEARNING_RATE=$LEARNING_RATE,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
    "$RUNNER"
)"

printf 'bernoulli-lr5x training=%s lr=%s save=%s\n' "$job_id" "$LEARNING_RATE" "$SAVE_DIR"
