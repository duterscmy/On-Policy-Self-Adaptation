#!/usr/bin/env bash
set -euo pipefail

# Scale-controlled one-step comparison on the exact frozen rollout used by
# the existing Vanilla/Bernoulli causal analysis. Unselected tokens contribute
# zero numerator but remain in the loss denominator.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_opd_one_step_causal.py"
FROZEN_SOURCE="${FROZEN_SOURCE:-$OPSA_ROOT/results/qwen3-1.7b-4b-one-step-causal-s1234/frozen_rollout_0.pt}"
HIGH_CONF_THRESHOLD="${HIGH_CONF_THRESHOLD:-0.9}"
THRESHOLD_TAG="${THRESHOLD_TAG:-${HIGH_CONF_THRESHOLD/./p}}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-highconf-one-step-p${THRESHOLD_TAG}-validnorm-s1234}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-12000}"

mkdir -p "$RESULT_DIR" "$OPSA_ROOT/logs"
[[ -f "$FROZEN_SOURCE" ]] || { echo "ERROR: missing frozen rollout $FROZEN_SOURCE" >&2; exit 1; }
FROZEN_TEMPLATE="$RESULT_DIR/frozen_rollout_{rollout_id}.pt"
FROZEN_ROLLOUT="$RESULT_DIR/frozen_rollout_0.pt"
if [[ ! -e "$FROZEN_ROLLOUT" ]]; then
  ln -s "$FROZEN_SOURCE" "$FROZEN_ROLLOUT"
fi

common_env=(
  METHOD=opd
  OPD_TOKEN_FILTER=high_conf
  OPD_HIGH_CONF_THRESHOLD="$HIGH_CONF_THRESHOLD"
  OPD_FILTER_NORMALIZATION=valid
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
  OPD_DIAGNOSTICS_INTERVAL=1
  LOAD_DEBUG_ROLLOUT_DATA="$FROZEN_TEMPLATE"
)

run_one_step() {
  local loss_type="$1"
  local coefficient="$2"
  local name="$3"
  local log_file="$RESULT_DIR/${name}.log"
  echo "Running $name: loss=$loss_type coef=$coefficient threshold=$HIGH_CONF_THRESHOLD normalization=valid"
  env "${common_env[@]}" \
    RUN_NAME="$name" \
    OPD_LOSS_TYPE="$loss_type" \
    OPD_KL_COEF="$coefficient" \
    SAVE_DEBUG_TRAIN_DATA="$RESULT_DIR/${name}-train-{rollout_id}.pt" \
    LOG_FILE="$log_file" \
    SAVE_DIR="$RESULT_DIR/no-checkpoint-$name" \
    bash "$RUNNER"
}

VANILLA_LOG="$RESULT_DIR/vanilla.log"
GEOMETRY_LOG="$RESULT_DIR/geometry.log"
BERNOULLI_LOG="$RESULT_DIR/bernoulli.log"
MATCHED_GEOMETRY_LOG="$RESULT_DIR/geometry-gradnorm-matched.log"
MATCHED_BERNOULLI_LOG="$RESULT_DIR/bernoulli-gradnorm-matched.log"

echo "[1/6] Vanilla"
run_one_step vanilla 1.0 vanilla
echo "[2/6] GC-OPD"
run_one_step geometry_corrected 1.0 geometry
echo "[3/6] Bernoulli"
run_one_step bernoulli 1.0 bernoulli

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
GEOMETRY_SCALE="$(python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" --geometry-log "$GEOMETRY_LOG" \
  --bernoulli-log "$BERNOULLI_LOG" --print-geometry-scale)"
BERNOULLI_SCALE="$(python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" --geometry-log "$GEOMETRY_LOG" \
  --bernoulli-log "$BERNOULLI_LOG" --print-bernoulli-scale)"

echo "[4/6] Gradient-norm-matched GC-OPD (scale=$GEOMETRY_SCALE)"
run_one_step geometry_corrected "$GEOMETRY_SCALE" geometry-gradnorm-matched
echo "[5/6] Gradient-norm-matched Bernoulli (scale=$BERNOULLI_SCALE)"
run_one_step bernoulli "$BERNOULLI_SCALE" bernoulli-gradnorm-matched

echo "[6/6] Summarize"
python3 "$ANALYZER" \
  --vanilla-log "$VANILLA_LOG" \
  --geometry-log "$GEOMETRY_LOG" \
  --bernoulli-log "$BERNOULLI_LOG" \
  --matched-geometry-log "$MATCHED_GEOMETRY_LOG" \
  --matched-bernoulli-log "$MATCHED_BERNOULLI_LOG" \
  --high-conf-threshold "$HIGH_CONF_THRESHOLD" \
  --filter-normalization valid \
  --output-dir "$RESULT_DIR/analysis"

echo "HIGH-CONFIDENCE ONE-STEP ANALYSIS FINISHED: $RESULT_DIR/analysis"
