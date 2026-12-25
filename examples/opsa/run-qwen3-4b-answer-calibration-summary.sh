#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$RESULT_ROOT/answer_calibration}"
BOOTSTRAP="${BOOTSTRAP:-10000}"
CAL_DATASET="${CAL_DATASET:-AIME24}"

export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
mkdir -p "$ANALYSIS_DIR"
cd "$SLIME_DIR"

dump_for() {
  local key="$1"
  local pt_dump="$RESULT_ROOT/$key/rollout_data/eval_0.pt"
  local jsonl_dump="$RESULT_ROOT/$key/rollout_data/eval_0.jsonl"
  if [[ -f "$pt_dump" ]]; then
    printf '%s\n' "$pt_dump"
  elif [[ -f "$jsonl_dump" ]]; then
    printf '%s\n' "$jsonl_dump"
  else
    echo "ERROR: missing calibration dump for $key" >&2
    return 1
  fi
}

BASE_DUMP="$(dump_for base)"
VANILLA_DUMP="$(dump_for vanilla)"
GEOMETRY_DUMP="$(dump_for geometry)"
BERNOULLI_DUMP="$(dump_for bernoulli)"
SURE_DUMP="$(dump_for sure)"
POWER_DUMP="$(dump_for power_update_matched)"
POWER_REFERENCE_DUMP="$(dump_for power_reference)"

BALANCED_DUMP=""
if [[ -f "$RESULT_ROOT/balanced/rollout_data/eval_0.pt" ]]; then
  BALANCED_DUMP="$RESULT_ROOT/balanced/rollout_data/eval_0.pt"
elif [[ -f "$RESULT_ROOT/balanced/rollout_data/eval_0.jsonl" ]]; then
  BALANCED_DUMP="$RESULT_ROOT/balanced/rollout_data/eval_0.jsonl"
fi

MODEL_ARGS=(
  --model "base:Base:$BASE_DUMP"
  --model "vanilla:Vanilla OPD (step 119):$VANILLA_DUMP"
  --model "geometry:Geometry-corrected OPD (step 39):$GEOMETRY_DUMP"
  --model "bernoulli:Bernoulli OPD (step 39):$BERNOULLI_DUMP"
)
if [[ -n "$BALANCED_DUMP" ]]; then
  MODEL_ARGS+=(--model "balanced:Balanced Bernoulli OPD (step 39):$BALANCED_DUMP")
fi
MODEL_ARGS+=(
  --model "sure:SuRe (step 139):$SURE_DUMP"
  --model "power:PowerOPD alpha=5 update-matched (step 119):$POWER_DUMP"
  --model "power_reference:PowerOPD alpha=5 reference-recipe (step 1499):$POWER_REFERENCE_DUMP"
)

python3 scripts/analyze_answer_calibration.py \
  --dataset "$CAL_DATASET" \
  --bins 10 \
  --bootstrap "$BOOTSTRAP" \
  --output-dir "$ANALYSIS_DIR" \
  "${MODEL_ARGS[@]}"

echo "ANSWER CALIBRATION ANALYSIS COMPLETE: $ANALYSIS_DIR"
