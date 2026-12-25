#!/usr/bin/env bash
set -euo pipefail

# Full-token OPD scale-control experiment.  Every valid response token remains
# in the objective; OPD_KL_COEF is a single fixed scalar estimated from the
# same frozen rollout by matching the initial full-parameter gradient norm to
# Vanilla OPD.  This preserves each objective's cross-confidence allocation.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"

OPD_LOSS_TYPE="${OPD_LOSS_TYPE:?set OPD_LOSS_TYPE}"
OPD_KL_COEF="${OPD_KL_COEF:?set OPD_KL_COEF}"
NUM_ROLLOUT="${NUM_ROLLOUT:?set NUM_ROLLOUT}"
RUN_NAME="${RUN_NAME:?set RUN_NAME}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: refusing to overwrite or resume an existing formal run: $SAVE_DIR" >&2
  exit 1
}

export METHOD=opd
export OPD_LOSS_TYPE OPD_KL_COEF
export OPD_TOKEN_FILTER=all
export OPD_FILTER_NORMALIZATION=valid
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME SAVE_DIR LOG_FILE NUM_ROLLOUT

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=12000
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

# Retain all checkpoints until every aligned evaluation has completed, then
# prune to the Avg@8-best model-only checkpoint.
export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export LEARNING_RATE=1e-6
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

export ROLLOUT_MEM_FRACTION=0.4
export OPD_TEACHER_MEM_FRACTION=0.25
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=4096
export OPD_TEACHER_DISABLE_CUDA_GRAPH=0

bash "$RUNNER"

for ((step = 19; step < NUM_ROLLOUT; step += 20)); do
  printf -v checkpoint '%s/iter_%07d' "$SAVE_DIR" "$step"
  [[ -d "$checkpoint" ]] || {
    echo "ERROR: checkpoint $step is missing; retaining everything" >&2
    exit 1
  }
  grep -q "eval $step: .*'eval/aime':" "$LOG_FILE" || {
    echo "ERROR: checkpoint $step has no completed AIME24 Avg@8 evaluation; retaining everything" >&2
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

echo "ALL-TOKEN GRADIENT-NORM-MATCHED RUN COMPLETE; ONLY THE AVG@8-BEST CHECKPOINT IS RETAINED"
