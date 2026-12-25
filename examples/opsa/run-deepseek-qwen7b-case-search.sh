#!/usr/bin/env bash
set -euo pipefail

# Generate saved AIME24 rollouts for the retained DeepSeek 1.5B -> 7B
# Vanilla/Bernoulli checkpoints.  These dumps are used only to shortlist
# Base-wrong + Vanilla-wrong + Bernoulli-correct case-study candidates; exact
# token probabilities and prefix continuations are scored in a later stage.

: "${METHOD:?METHOD must be vanilla or bernoulli}"
: "${RESULT_ROOT:?RESULT_ROOT is required}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-deepseek-r1-distill-best-checkpoint.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_truncated_eval_dump.py"

case "$METHOD" in
  vanilla)
    RUN_ID="deepseek1p5b-qwen7b-vanilla-step99-case-search"
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16"
    CHECKPOINT_STEP=99
    ;;
  bernoulli)
    RUN_ID="deepseek1p5b-qwen7b-bernoulli-step299-case-search"
    CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16"
    CHECKPOINT_STEP=299
    ;;
  *)
    echo "ERROR: METHOD must be vanilla or bernoulli, got $METHOD" >&2
    exit 2
    ;;
esac

RESULT_DIR="$RESULT_ROOT/$METHOD"
DEBUG_DUMP="$RESULT_DIR/rollout_data/{rollout_id}.pt"
mkdir -p "$RESULT_DIR/rollout_data" "$OPSA_ROOT/logs"

export RUN_ID CHECKPOINT_ROOT CHECKPOINT_STEP DEBUG_DUMP
export BASE_MODEL=0
export ACTOR_GPUS=1
export ROLLOUT_GPUS=1
export EVAL_SUITE=aime24
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-8}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"
export DISABLE_THINKING=0
export SEED=1234
export ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.75}"
export DEBUG_EVAL_CHECKPOINT_INTERVAL="${DEBUG_EVAL_CHECKPOINT_INTERVAL:-16}"
export LOG_FILE="$OPSA_ROOT/logs/${RUN_ID}-${SLURM_JOB_ID:-manual}.log"

"$RUNNER"

python3 "$ANALYZER" \
  --dump "$RESULT_DIR/rollout_data/eval_0.pt" \
  --output-json "$RESULT_DIR/summary.json" \
  --output-md "$RESULT_DIR/summary.md" \
  --method "$METHOD" \
  --step "$CHECKPOINT_STEP" \
  --max-response-len "$EVAL_MAX_RESPONSE_LEN"

