#!/usr/bin/env bash
set -euo pipefail

# One causal comparison: identical base weights, token IDs, teacher scores,
# optimizer hyperparameters, and one update. A third Bernoulli update scales
# OPD_KL_COEF to match Vanilla's raw parameter-gradient norm.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_opd_one_step_causal.py"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-one-step-causal-s1234}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-12000}"

mkdir -p "$RESULT_DIR" "$OPSA_ROOT/logs"
FROZEN_TEMPLATE="$RESULT_DIR/frozen_rollout_{rollout_id}.pt"
FROZEN_ROLLOUT="$RESULT_DIR/frozen_rollout_0.pt"
VANILLA_LOG="$RESULT_DIR/vanilla.log"
BERNOULLI_LOG="$RESULT_DIR/bernoulli.log"
MATCHED_LOG="$RESULT_DIR/bernoulli_gradnorm_matched.log"

common_env=(
  METHOD=opd
  OPD_TOKEN_FILTER=all
  RUN_EVAL=0
  RETAIN_BEST_AND_LAST=0
  SAVE_CHECKPOINTS=0
  NO_SAVE_OPTIM=1
  NO_LOAD_OPTIM=1
  NUM_ROLLOUT=1
  ROLLOUT_BATCH_SIZE="$ROLLOUT_BATCH_SIZE"
  N_SAMPLES=1
  GLOBAL_BATCH_SIZE="$ROLLOUT_BATCH_SIZE"
  MAX_RESPONSE_LEN="$MAX_RESPONSE_LEN"
  SEED=1234
  ROLLOUT_SEED=42
)

echo "[1/5] Generate and freeze one on-policy rollout batch"
if [[ -f "$FROZEN_ROLLOUT" ]]; then
  echo "Reusing existing frozen rollout: $FROZEN_ROLLOUT"
else
  env "${common_env[@]}" \
    RUN_NAME=opd-one-step-frozen-rollout \
    OPD_LOSS_TYPE=vanilla \
    DEBUG_ROLLOUT_ONLY=1 \
    SAVE_DEBUG_ROLLOUT_DATA="$FROZEN_TEMPLATE" \
    LOG_FILE="$RESULT_DIR/generate.log" \
    SAVE_DIR="$RESULT_DIR/no-checkpoint-generate" \
    bash "$RUNNER"
fi
[[ -f "$FROZEN_ROLLOUT" ]] || { echo "ERROR: missing $FROZEN_ROLLOUT" >&2; exit 1; }

run_one_step() {
  local loss_type="$1"
  local coefficient="$2"
  local name="$3"
  local log_file="$4"
  echo "Running $name with OPD coefficient $coefficient"
  env "${common_env[@]}" \
    RUN_NAME="$name" \
    OPD_LOSS_TYPE="$loss_type" \
    OPD_KL_COEF="$coefficient" \
    OPD_DIAGNOSTICS_INTERVAL=1 \
    LOAD_DEBUG_ROLLOUT_DATA="$FROZEN_TEMPLATE" \
    SAVE_DEBUG_TRAIN_DATA="$RESULT_DIR/${name}-train-{rollout_id}.pt" \
    LOG_FILE="$log_file" \
    SAVE_DIR="$RESULT_DIR/no-checkpoint-$name" \
    bash "$RUNNER"
}

echo "[2/5] Vanilla one-step update"
run_one_step vanilla 1.0 vanilla "$VANILLA_LOG"

echo "[3/5] Bernoulli one-step update"
run_one_step bernoulli 1.0 bernoulli "$BERNOULLI_LOG"

echo "[4/5] Gradient-norm-matched Bernoulli update"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
MATCH_SCALE="$(python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" \
  --bernoulli-log "$BERNOULLI_LOG" \
  --print-bernoulli-scale)"
run_one_step bernoulli "$MATCH_SCALE" bernoulli-gradnorm-matched "$MATCHED_LOG"

echo "[5/5] Summarize causal comparison"
python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" \
  --bernoulli-log "$BERNOULLI_LOG" \
  --matched-bernoulli-log "$MATCHED_LOG" \
  --output-dir "$RESULT_DIR/analysis"

echo "ONE-STEP CAUSAL ANALYSIS FINISHED: $RESULT_DIR/analysis"
