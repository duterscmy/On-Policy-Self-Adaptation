#!/usr/bin/env bash
set -euo pipefail

# Top-K KL OPD in the primary setting (Qwen3-4B-Instruct-2507 -> Qwen3-1.7B,
# non-thinking): one forward-KL and one reverse-KL run. Everything except the
# objective, K and the output paths follows the main Bernoulli OPD seed-1234
# run: 64 rollouts per update, 12000-token training cap, T=1/top-p=1 sampling,
# lr 1e-6, clip-grad 1.0, AIME24 Avg@32 every 20 updates. Each training job is
# followed by the AIME24-best checkpoint's four remaining benchmarks.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-best-expanded-after-training.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TEACHER="${TEACHER:-$HOME/opsa-models/Qwen3-4B-Instruct-2507}"
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
TOP_K="${TOP_K:-32}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
DRY_RUN="${DRY_RUN:-0}"

[[ -x "$TRAIN_RUNNER" ]] || { echo "ERROR: missing $TRAIN_RUNNER" >&2; exit 1; }
[[ -x "$EVAL_RUNNER" ]] || { echo "ERROR: missing $EVAL_RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

for spec in "topk_forward_kl:fkl" "topk_reverse_kl:rkl"; do
  IFS=: read -r loss_type short <<<"$spec"
  run_name="opd-${loss_type//_/-}-k${TOP_K}-all-${NUM_ROLLOUT}-s${SEED}"
  save_dir="$OPSA_ROOT/outputs/qwen3-1.7b-$run_name"
  [[ ! -e "$save_dir" ]] || { echo "ERROR: output already exists: $save_dir" >&2; exit 1; }
  exports="ALL,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=$NUM_ROLLOUT,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=12000,EVAL_MAX_RESPONSE_LEN=32768,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,METHOD=opd,OPD_LOSS_TYPE=$loss_type,OPD_TOPK_K=$TOP_K,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER,RUN_NAME=$run_name,SAVE_DIR=$save_dir,SEED=$SEED,ROLLOUT_SEED=$ROLLOUT_SEED"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "$loss_type: $exports"
    continue
  fi
  train_job="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=36:00:00 \
    --job-name="opd-topk-$short" \
    --output="$OPSA_ROOT/logs/study-%x-%j.log" \
    --export="$exports" \
    "$TRAIN_RUNNER")"
  train_log="$OPSA_ROOT/logs/qwen3-1.7b-$run_name-$train_job.log"
  eval_job="$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
    --dependency="afterok:$train_job" \
    --job-name="eval-topk-$short" \
    --output="$OPSA_ROOT/logs/expanded-eval-$run_name-%j.log" \
    --export="ALL,RUN_ID=$run_name,CHECKPOINT_ROOT=$save_dir,TRAIN_LOG=$train_log,ROLLOUT_SEED=$ROLLOUT_SEED" \
    "$EVAL_RUNNER")"
  echo "$loss_type training=$train_job best-checkpoint-eval=$eval_job"
  echo "  save-dir=$save_dir"
  echo "  train-log=$train_log"
done
