#!/usr/bin/env bash
set -euo pipefail

# Qwen3-1.7B thinking -> Qwen3-4B-Thinking-2507 Vanilla OPD.
# Training-time validation uses AIME24 Avg@8 at a 38,912-token cap.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Thinking-2507"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
RUN_NAME="qwen3-4b-thinking-opd-vanilla-200-s${SEED}-avg8"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite or resume $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q4bt-vanilla-a8 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=vanilla,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=200,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384,ROLLOUT_TEMPERATURE=0.6,ROLLOUT_TOP_P=0.95,ROLLOUT_TOP_K=20,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=20,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=8,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,DISABLE_THINKING=0,ROLLOUT_MEM_FRACTION=0.25,OPD_TEACHER_MEM_FRACTION=0.25,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,LEARNING_RATE=1e-6,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
  "$RUNNER")"

printf 'training=%s save=%s\n' "$job_id" "$SAVE_DIR"
