#!/usr/bin/env bash
set -euo pipefail

# Calibrate PowerOPD against Vanilla on the exact same frozen rollout.
# The target is one-step mean |delta log p|, not a sampled-logit proxy or raw
# gradient norm.  This makes the calibration meaningful under Adam.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_poweropd_update_match.py"
POWER_ALPHA="${POWER_ALPHA:-5}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-poweropd-a${POWER_ALPHA}-update-match-s1234}"
FROZEN_SOURCE="$OPSA_ROOT/results/qwen3-1.7b-4b-one-step-causal-s1234/frozen_rollout_{rollout_id}.pt"
FROZEN_ROLLOUT="$OPSA_ROOT/results/qwen3-1.7b-4b-one-step-causal-s1234/frozen_rollout_0.pt"
BASE_LR="${BASE_LR:-1e-6}"

mkdir -p "$RESULT_DIR" "$OPSA_ROOT/logs"
[[ -f "$FROZEN_ROLLOUT" ]] || { echo "ERROR: missing frozen rollout $FROZEN_ROLLOUT" >&2; exit 1; }
[[ -x "$RUNNER" ]] || { echo "ERROR: missing runner $RUNNER" >&2; exit 1; }
[[ -f "$ANALYZER" ]] || { echo "ERROR: missing analyzer $ANALYZER" >&2; exit 1; }

VANILLA_LOG="$RESULT_DIR/vanilla.log"
POWER_LOG="$RESULT_DIR/power_alpha${POWER_ALPHA}_unmatched.log"
MATCHED_LOG="$RESULT_DIR/power_alpha${POWER_ALPHA}_update_matched.log"
MATCHED_LR_FILE="$RESULT_DIR/matched_learning_rate.txt"

common_env=(
  METHOD=opd
  OPD_TOKEN_FILTER=all
  RUN_EVAL=0
  RETAIN_BEST_AND_LAST=0
  SAVE_CHECKPOINTS=0
  NO_SAVE_OPTIM=1
  NO_LOAD_OPTIM=1
  NUM_ROLLOUT=1
  ROLLOUT_BATCH_SIZE=64
  N_SAMPLES=1
  GLOBAL_BATCH_SIZE=64
  MAX_RESPONSE_LEN=12000
  MAX_TOKENS_PER_GPU=16384
  SEED=1234
  ROLLOUT_SEED=42
  DISABLE_THINKING=1
  OPD_DIAGNOSTICS_INTERVAL=1
  LOAD_DEBUG_ROLLOUT_DATA="$FROZEN_SOURCE"
)

run_one_step() {
  local loss_type="$1"
  local learning_rate="$2"
  local name="$3"
  local log_file="$4"
  echo "Running $name loss=$loss_type lr=$learning_rate"
  env "${common_env[@]}" \
    RUN_NAME="$name" \
    OPD_LOSS_TYPE="$loss_type" \
    OPD_POWER_ALPHA="$POWER_ALPHA" \
    OPD_KL_COEF=1 \
    LEARNING_RATE="$learning_rate" \
    SAVE_DEBUG_TRAIN_DATA="$RESULT_DIR/${name}-train-{rollout_id}.pt" \
    LOG_FILE="$log_file" \
    SAVE_DIR="$RESULT_DIR/no-checkpoint-$name" \
    bash "$RUNNER"
}

run_one_step vanilla "$BASE_LR" vanilla "$VANILLA_LOG"
run_one_step power_opd "$BASE_LR" "power-alpha${POWER_ALPHA}-unmatched" "$POWER_LOG"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
MATCHED_LR="$(python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" \
  --power-log "$POWER_LOG" \
  --power-alpha "$POWER_ALPHA" \
  --base-learning-rate "$BASE_LR" \
  --print-matched-learning-rate)"
python3 - "$MATCHED_LR" <<'PY'
import math
import sys
value = float(sys.argv[1])
if not math.isfinite(value) or not 1e-8 <= value <= 1e-4:
    raise SystemExit(f"unsafe matched learning rate: {value}")
PY
printf '%s\n' "$MATCHED_LR" > "$MATCHED_LR_FILE"

run_one_step power_opd "$MATCHED_LR" "power-alpha${POWER_ALPHA}-update-matched" "$MATCHED_LOG"

python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" \
  --power-log "$POWER_LOG" \
  --matched-power-log "$MATCHED_LOG" \
  --power-alpha "$POWER_ALPHA" \
  --base-learning-rate "$BASE_LR" \
  --output "$RESULT_DIR/summary.json"

echo "POWEROPD ALPHA=$POWER_ALPHA UPDATE-MATCH CALIBRATION FINISHED: lr=$MATCHED_LR"
