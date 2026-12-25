#!/usr/bin/env bash
set -euo pipefail

# Qwen3-1.7B -> Qwen3-8B-DAPO, no-thinking Hybrid OPD:
#   pS > 0.5  -> Bernoulli OPD
#   pS <= 0.5 -> Vanilla OPD
# Train for 200 updates and evaluate AIME24 Avg@8 every 20 updates. Saved
# checkpoints are model-only; after all evaluations succeed, retain only the
# AIME24-best checkpoint.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
RUN_NAME="${RUN_NAME:-qwen3-8b-dapo-opd-hybrid-p0p5-all-200-s${SEED}-avg8}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: refusing to overwrite or resume an existing run: $SAVE_DIR" >&2
  exit 1
}

export METHOD=opd
export OPD_LOSS_TYPE=hybrid
export OPD_HYBRID_THRESHOLD=0.5
export OPD_TOKEN_FILTER=all
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME SAVE_DIR LOG_FILE

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export NUM_ROLLOUT=200
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=8192
export MAX_TOKENS_PER_GPU=16384
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=1.0
export ROLLOUT_TOP_K=-1

export EVAL_MAX_RESPONSE_LEN=32768
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export EVAL_INTERVAL=20
export SAVE_INTERVAL=20
export N_SAMPLES_PER_EVAL_PROMPT=8
export RUN_EVAL=1

# Keep model-only checkpoints until every matching evaluation is verified;
# then prune atomically to the single best AIME24 checkpoint.
export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export LEARNING_RATE=1e-6
export SEED ROLLOUT_SEED
export DISABLE_THINKING=1

# Conservative co-location settings for the 8B teacher. These are lower than
# the already stable 0.20/0.20 Balanced run to leave additional OOM headroom.
export ROLLOUT_MEM_FRACTION=0.18
export OPD_TEACHER_MEM_FRACTION=0.18
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=1024
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200

bash "$RUNNER"

for step in 19 39 59 79 99 119 139 159 179 199; do
  printf -v checkpoint '%s/iter_%07d' "$SAVE_DIR" "$step"
  [[ -d "$checkpoint" ]] || {
    echo "ERROR: checkpoint $step is missing; retaining all completed checkpoints" >&2
    exit 1
  }
  grep -q "eval $step: .*'eval/aime':" "$LOG_FILE" || {
    echo "ERROR: checkpoint $step has no completed AIME24 evaluation; retaining everything" >&2
    exit 1
  }
done

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
cd "$SLIME_DIR"
python3 scripts/retain_best_checkpoint.py \
  --save-dir "$SAVE_DIR" \
  --log-file "$LOG_FILE" \
  --metric eval/aime \
  --best-only \
  --apply

echo "8B-RL HYBRID OPD COMPLETE; ONLY THE AIME24-BEST MODEL CHECKPOINT IS RETAINED"
