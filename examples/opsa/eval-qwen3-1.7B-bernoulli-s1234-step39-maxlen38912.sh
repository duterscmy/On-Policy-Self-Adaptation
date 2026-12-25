#!/usr/bin/env bash
set -euo pipefail

: "${EVAL_SUITE:?EVAL_SUITE is required}"
: "${N_SAMPLES_PER_EVAL_PROMPT:?N_SAMPLES_PER_EVAL_PROMPT is required}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912}"
RESULT_DIR="$RESULT_ROOT/$EVAL_SUITE"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_truncated_eval_dump.py"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

mkdir -p "$RESULT_DIR/rollout_data" "$OPSA_ROOT/logs"

export RUN_ID="qwen3-1.7b-opd-bernoulli-s1234-step39-${EVAL_SUITE}-maxlen38912"
export BASE_MODEL=0
export CHECKPOINT_ROOT
export CHECKPOINT_STEP=39
export ACTOR_GPUS=1
export ROLLOUT_GPUS=1
export EVAL_SUITE
export N_SAMPLES_PER_EVAL_PROMPT
export EVAL_MAX_RESPONSE_LEN=38912
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export DISABLE_THINKING=1
export SEED=1234
export ROLLOUT_SEED=42
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.75}"
export DEBUG_DUMP="$RESULT_DIR/rollout_data/{rollout_id}.pt"
export DEBUG_EVAL_CHECKPOINT_INTERVAL="${DEBUG_EVAL_CHECKPOINT_INTERVAL:-8}"
export LOG_FILE="$OPSA_ROOT/logs/${RUN_ID}-${SLURM_JOB_ID:-manual}.log"

"$RUNNER"

python3 "$ANALYZER" \
  --dump "$RESULT_DIR/rollout_data/eval_0.pt" \
  --output-json "$RESULT_DIR/summary.json" \
  --output-md "$RESULT_DIR/summary.md" \
  --method "bernoulli-s1234-$EVAL_SUITE-maxlen38912" \
  --step 39 \
  --max-response-len 38912

