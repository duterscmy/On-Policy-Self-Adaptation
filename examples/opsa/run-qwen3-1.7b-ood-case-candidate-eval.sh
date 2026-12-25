#!/usr/bin/env bash
set -euo pipefail

: "${METHOD:?METHOD must be base or vanilla}"
: "${CANDIDATE_DATA:?CANDIDATE_DATA is required}"
: "${RESULT_DIR:?RESULT_DIR is required}"

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
ANALYZER="$SLIME_DIR/scripts/analyze_truncated_eval_dump.py"

[[ -f "$CANDIDATE_DATA" ]] || { echo "ERROR: missing $CANDIDATE_DATA" >&2; exit 1; }
mkdir -p "$RESULT_DIR/rollout_data" "$OPSA_ROOT/logs"

export ACTOR_GPUS=1
export ROLLOUT_GPUS=1
export EVAL_SUITE=aime25
export AIME25_DATA="$CANDIDATE_DATA"
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-4}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export EVAL_TEMPERATURE=0.7
export EVAL_TOP_P=0.8
export EVAL_TOP_K=20
export DISABLE_THINKING=1
export SEED=1234
export ROLLOUT_SEED=42
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.75}"
export DEBUG_DUMP="$RESULT_DIR/rollout_data/{rollout_id}.pt"
export DEBUG_EVAL_CHECKPOINT_INTERVAL=8

case "$METHOD" in
  base)
    export RUN_ID=qwen3-1.7b-base-ood-case-candidates
    export BASE_MODEL=1
    export CHECKPOINT_STEP=0
    ;;
  vanilla)
    export RUN_ID=qwen3-1.7b-vanilla-step119-ood-case-candidates
    export BASE_MODEL=0
    export CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b"
    export CHECKPOINT_STEP=119
    ;;
  *)
    echo "ERROR: METHOD must be base or vanilla, got $METHOD" >&2
    exit 1
    ;;
esac

export LOG_FILE="$OPSA_ROOT/logs/${RUN_ID}-${SLURM_JOB_ID:-manual}.log"
"$RUNNER"

python3 "$ANALYZER" \
  --dump "$RESULT_DIR/rollout_data/eval_0.pt" \
  --output-json "$RESULT_DIR/summary.json" \
  --output-md "$RESULT_DIR/summary.md" \
  --method "$METHOD-ood-case-candidates" \
  --step "$CHECKPOINT_STEP" \
  --max-response-len "$EVAL_MAX_RESPONSE_LEN"
