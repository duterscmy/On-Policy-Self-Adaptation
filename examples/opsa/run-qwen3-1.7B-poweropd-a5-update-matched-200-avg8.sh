#!/usr/bin/env bash
set -euo pipefail

# PowerOPD with a fixed LR calibrated to match Vanilla's initial
# one-step mean |delta log p| on an exact shared frozen rollout.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
POWER_ALPHA="${POWER_ALPHA:-5}"
CALIBRATION_DIR="${CALIBRATION_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-poweropd-a${POWER_ALPHA}-update-match-s1234}"
MATCHED_LR_FILE="$CALIBRATION_DIR/matched_learning_rate.txt"
TEACHER="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
RUN_NAME="${RUN_NAME:-opd-poweropd-a${POWER_ALPHA}-update-matched-all-200-s1234-avg8}"
SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/qwen3-1.7b-$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner $RUNNER" >&2; exit 1; }
[[ -f "$TEACHER/config.json" ]] || { echo "ERROR: missing teacher $TEACHER" >&2; exit 1; }
[[ -f "$MATCHED_LR_FILE" ]] || { echo "ERROR: missing calibration $MATCHED_LR_FILE" >&2; exit 1; }
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: refusing to overwrite or resume $SAVE_DIR" >&2
  exit 1
}
LEARNING_RATE="$(tr -d '[:space:]' < "$MATCHED_LR_FILE")"

export METHOD=opd
export OPD_LOSS_TYPE=power_opd
export OPD_POWER_ALPHA="$POWER_ALPHA"
export OPD_TOKEN_FILTER=all
export OPD_TEACHER_MODEL="$TEACHER"
export OPD_KL_COEF=1
export RUN_NAME SAVE_DIR LOG_FILE LEARNING_RATE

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
export N_SAMPLES_PER_EVAL_PROMPT=8
export RUN_EVAL=1

export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
export OPD_DIAGNOSTICS_INTERVAL=20
export SEED=1234
export ROLLOUT_SEED=42
export DISABLE_THINKING=1

export ROLLOUT_MEM_FRACTION=0.4
export OPD_TEACHER_MEM_FRACTION=0.25
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=4096
export OPD_TEACHER_DISABLE_CUDA_GRAPH=0

echo "PowerOPD alpha=$POWER_ALPHA update-matched LR: $LEARNING_RATE"
bash "$RUNNER"

for step in 19 39 59 79 99 119 139 159 179 199; do
  printf -v checkpoint '%s/iter_%07d' "$SAVE_DIR" "$step"
  [[ -d "$checkpoint" ]] || {
    echo "ERROR: checkpoint $step missing; retaining all existing checkpoints" >&2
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
  --save-dir "$SAVE_DIR" \
  --log-file "$LOG_FILE" \
  --metric eval/aime \
  --best-only \
  --apply

echo "UPDATE-MATCHED POWEROPD RUN COMPLETE; ONLY AVG@8-BEST MODEL CHECKPOINT RETAINED"
