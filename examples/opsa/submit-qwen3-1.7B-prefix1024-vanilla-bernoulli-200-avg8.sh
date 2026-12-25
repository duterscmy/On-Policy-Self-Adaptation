#!/usr/bin/env bash
set -euo pipefail

# Primary Qwen3-1.7B -> Qwen3-4B-Instruct-2507 prefix-distillation study.
# The training rollout is terminated after 1,024 response tokens, matching the
# prefix-OPD semantics of arXiv:2602.15260. Evaluation remains full length.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_one() {
  local loss_type="$1"
  local run_name="prefix1024-opd-${loss_type}-all-200-s${SEED}-avg8"
  local save_dir="$OPSA_ROOT/outputs/qwen3-1.7b-$run_name"
  local job_name="q17-prefix1024-${loss_type}"

  [[ ! -e "$save_dir" ]] || {
    echo "ERROR: refusing to overwrite existing output: $save_dir" >&2
    return 1
  }

  sbatch --parsable \
    -A "$ACCOUNT" \
    -p "$PARTITION" \
    --nodes=1 \
    --gres=gpu:4 \
    --time="$TIME_LIMIT" \
    --job-name="$job_name" \
    --output="$OPSA_ROOT/logs/prefix1024-%x-%j.log" \
    --export="ALL,METHOD=opd,OPD_LOSS_TYPE=$loss_type,OPD_TOKEN_FILTER=all,RUN_NAME=$run_name,SAVE_DIR=$save_dir,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=200,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=1024,MAX_TOKENS_PER_GPU=16384,ROLLOUT_TEMPERATURE=1.0,ROLLOUT_TOP_P=1.0,ROLLOUT_TOP_K=-1,EVAL_MAX_RESPONSE_LEN=32168,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=8,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,LEARNING_RATE=1e-6,LR_WARMUP_FRACTION=0.0,WEIGHT_DECAY=0.1,ADAM_BETA1=0.9,ADAM_BETA2=0.98,CLIP_GRAD=1.0,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.25,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED" \
    "$RUNNER"
}

printf 'vanilla '
submit_one vanilla
printf 'bernoulli '
submit_one bernoulli

