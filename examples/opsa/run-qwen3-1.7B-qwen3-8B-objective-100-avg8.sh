#!/usr/bin/env bash
set -euo pipefail

# Official Qwen3-8B teacher. OBJECTIVE: sure, power_matched, or balanced.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
TEACHER="$OPSA_ROOT/models/Qwen3-8B"
OBJECTIVE="${OBJECTIVE:?set OBJECTIVE=sure, power_matched, or balanced}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

case "$OBJECTIVE" in
  sure)
    OPD_LOSS_TYPE=sure
    RUN_STEM="qwen3-8b-opd-sure-a1-100-s${SEED}-avg8"
    LEARNING_RATE=1e-6
    ;;
  power_matched)
    OPD_LOSS_TYPE=power_opd
    RUN_STEM="qwen3-8b-opd-poweropd-a5-update-matched-100-s${SEED}-avg8"
    MATCHED_LR_FILE="$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-poweropd-a5-update-match-s1234/matched_learning_rate.txt"
    [[ -f "$MATCHED_LR_FILE" ]] || { echo "ERROR: missing official-8B calibration: $MATCHED_LR_FILE" >&2; exit 1; }
    LEARNING_RATE="$(tr -d '[:space:]' < "$MATCHED_LR_FILE")"
    ;;
  balanced)
    OPD_LOSS_TYPE=balanced_bernoulli
    RUN_STEM="qwen3-8b-opd-balanced-bernoulli-a0.5-b10-w5-100-s${SEED}-avg8"
    LEARNING_RATE=1e-6
    ;;
  *) echo "ERROR: unsupported OBJECTIVE=$OBJECTIVE" >&2; exit 2 ;;
esac

RUN_NAME="${RUN_NAME:-$RUN_STEM}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing official Qwen3-8B teacher: $TEACHER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: refusing to overwrite or resume: $SAVE_DIR" >&2
  exit 1
}

export METHOD=opd OPD_LOSS_TYPE OPD_TOKEN_FILTER=all OPD_TEACHER_MODEL="$TEACHER" OPD_KL_COEF=1
export OPD_SURE_ALPHA=1.0 OPD_POWER_ALPHA=5
export OPD_BALANCE_ALPHA=0.5 OPD_BALANCE_BINS=10 OPD_BALANCE_MAX_WEIGHT=5.0
export RUN_NAME SAVE_DIR LOG_FILE LEARNING_RATE

export ACTOR_GPUS=2 ROLLOUT_GPUS=2
export NUM_ROLLOUT=100 ROLLOUT_BATCH_SIZE=64 N_SAMPLES=1 GLOBAL_BATCH_SIZE=64
export MAX_RESPONSE_LEN=8192 MAX_TOKENS_PER_GPU=16384
export ROLLOUT_TEMPERATURE=1.0 ROLLOUT_TOP_P=1.0 ROLLOUT_TOP_K=-1

export EVAL_MAX_RESPONSE_LEN=32768 EVAL_TEMPERATURE=0.7 EVAL_TOP_P=0.8 EVAL_TOP_K=20
export EVAL_INTERVAL=20 SAVE_INTERVAL=20 N_SAMPLES_PER_EVAL_PROMPT=8 RUN_EVAL=1

export RETAIN_BEST_AND_LAST=0 NO_SAVE_OPTIM=1 OPD_DIAGNOSTICS_INTERVAL=20
export SEED ROLLOUT_SEED DISABLE_THINKING=1
export ROLLOUT_MEM_FRACTION=0.20 OPD_TEACHER_MEM_FRACTION=0.20
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048 OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200

echo "Starting official-Qwen3-8B objective=$OBJECTIVE loss=$OPD_LOSS_TYPE lr=$LEARNING_RATE"
bash "$RUNNER"

for step in 19 39 59 79 99; do
  printf -v checkpoint '%s/iter_%07d' "$SAVE_DIR" "$step"
  [[ -d "$checkpoint" ]] || {
    echo "ERROR: checkpoint $step missing; retaining all completed checkpoints" >&2
    exit 1
  }
  grep -q "eval $step: .*'eval/aime':" "$LOG_FILE" || {
    echo "ERROR: checkpoint $step lacks completed AIME24 Avg@8; retaining all checkpoints" >&2
    exit 1
  }
done

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
cd "$SLIME_DIR"
python3 scripts/retain_best_checkpoint.py \
  --save-dir "$SAVE_DIR" --log-file "$LOG_FILE" --metric eval/aime --best-only --apply

echo "OFFICIAL QWEN3-8B $OBJECTIVE COMPLETE; ONLY THE AIME24 AVG@8-BEST MODEL IS RETAINED"
