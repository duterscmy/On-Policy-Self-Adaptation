#!/usr/bin/env bash
set -euo pipefail

# Continue the interrupted Qwen3-1.7B -> Qwen3-4B-Instruct-2507 Hybrid OPD
# experiment after an independent AIME24 Avg@32 evaluation of step 19.
#
# The retained step-19 checkpoint is model-only, so the optimizer is
# reinitialized while the model weights and global iteration are preserved.
# New checkpoints also omit optimizer state to stay within the disk budget.
# Nothing is pruned until all expected checkpoint-aligned evaluations have
# completed; afterwards only the AIME24-best checkpoint is retained.

: "${STEP19_EVAL_LOG:?STEP19_EVAL_LOG is required}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32"
ORIGINAL_LOG="$OPSA_ROOT/logs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32-3787934.log"
CONT_LOG="$OPSA_ROOT/logs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32-continue-${SLURM_JOB_ID:-manual}.log"
COMBINED_LOG="$OPSA_ROOT/logs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32-combined-${SLURM_JOB_ID:-manual}.log"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER" >&2; exit 1; }
[[ -f "$ORIGINAL_LOG" ]] || { echo "ERROR: missing original log: $ORIGINAL_LOG" >&2; exit 1; }
[[ -f "$STEP19_EVAL_LOG" ]] || { echo "ERROR: missing step-19 eval log: $STEP19_EVAL_LOG" >&2; exit 1; }
[[ -d "$SAVE_DIR/iter_0000019" ]] || { echo "ERROR: missing step-19 checkpoint" >&2; exit 1; }
[[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "19" ]] || {
  echo "ERROR: latest Hybrid checkpoint is not step 19" >&2
  exit 1
}
grep -q "eval 0: .*'eval/aime':" "$ORIGINAL_LOG" || {
  echo "ERROR: original step-0 evaluation is incomplete" >&2
  exit 1
}
grep -q "eval 0: .*'eval/aime24':" "$STEP19_EVAL_LOG" || {
  echo "ERROR: independent step-19 AIME24 evaluation is incomplete" >&2
  exit 1
}

export METHOD=opd
export OPD_LOSS_TYPE=hybrid
export OPD_HYBRID_THRESHOLD=0.5
export OPD_TOKEN_FILTER=all
export OPD_TEACHER_MODEL="$TEACHER"
export RUN_NAME=opd-hybrid-p0p5-all-200-s1234-avg32-continue
export SAVE_DIR LOG_FILE="$CONT_LOG"

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export NUM_ROLLOUT=200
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
export N_SAMPLES_PER_EVAL_PROMPT=32
export RUN_EVAL=1

# Preserve every model until its matching evaluation succeeds.  The explicit
# verification below is the only gate that permits final pruning.
export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
# The retained step-19 checkpoint is model-only. Reinitialize the optimizer
# while preserving the trained model weights and global iteration.
export NO_LOAD_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export LEARNING_RATE=1e-6
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

# The interrupted run used 0.40 + 0.25 for rollout + co-located teacher and
# exhausted the rollout GPU during a long AIME sample.  These values match the
# subsequently stable four-GPU runs without changing sampling semantics.
export ROLLOUT_MEM_FRACTION=0.25
export OPD_TEACHER_MEM_FRACTION=0.20
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200

bash "$RUNNER"

for step in 39 59 79 99 119 139 159 179 199; do
  printf -v checkpoint '%s/iter_%07d' "$SAVE_DIR" "$step"
  [[ -d "$checkpoint" ]] || {
    echo "ERROR: checkpoint $step is missing; retaining everything" >&2
    exit 1
  }
  grep -q "eval $step: .*'eval/aime':" "$CONT_LOG" || {
    echo "ERROR: checkpoint $step has no completed AIME24 evaluation; retaining everything" >&2
    exit 1
  }
done

# Normalize the standalone evaluator's dataset key so the existing retention
# utility can compare step 19 with the in-training eval/aime records.
{
  cat "$ORIGINAL_LOG"
  sed 's#eval/aime24#eval/aime#g; s#eval 0:#eval 19:#g' "$STEP19_EVAL_LOG"
  cat "$CONT_LOG"
} > "$COMBINED_LOG"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
cd "$SLIME_DIR"
python3 scripts/retain_best_checkpoint.py \
  --save-dir "$SAVE_DIR" \
  --log-file "$COMBINED_LOG" \
  --metric eval/aime \
  --best-only \
  --apply

echo "HYBRID OPD RESUME COMPLETE; ONLY THE AIME24-BEST CHECKPOINT IS RETAINED"
echo "combined-log=$COMBINED_LOG"
