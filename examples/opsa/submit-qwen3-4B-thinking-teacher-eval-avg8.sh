#!/usr/bin/env bash
set -euo pipefail

# Qwen3-4B-Thinking-2507 five-benchmark evaluation:
# AIME24/AIME25/HMMT25/AMC23 use 8 samples per prompt; MATH500 uses 1.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-expanded-suite.sh"
HF_CKPT="$OPSA_ROOT/models/Qwen3-4B-Thinking-2507"
MCORE_CKPT="$OPSA_ROOT/models/Qwen3-4B-Thinking-2507_torch_dist"
MODEL_ARGS_SCRIPT="$SLIME_DIR/scripts/models/qwen3-4B.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
[[ -f "$HF_CKPT/config.json" ]] || { echo "ERROR: missing $HF_CKPT/config.json" >&2; exit 1; }
[[ -f "$MCORE_CKPT/latest_checkpointed_iteration.txt" ]] || { echo "ERROR: missing converted checkpoint $MCORE_CKPT" >&2; exit 1; }
[[ -f "$MODEL_ARGS_SCRIPT" ]] || { echo "ERROR: missing $MODEL_ARGS_SCRIPT" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q4bt-five-a8 --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=qwen3-4b-thinking-2507-teacher-a8,MODEL_KIND=base,HF_CKPT=$HF_CKPT,MCORE_CKPT=$MCORE_CKPT,MODEL_ARGS_SCRIPT=$MODEL_ARGS_SCRIPT,MODEL_ARGS_ROTARY_BASE=5000000,DISABLE_THINKING=0,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=20,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.65,EXPANDED_REPEAT=8,MATH500_REPEAT=1" \
  "$RUNNER")"

printf 'teacher_five_benchmark_eval=%s\n' "$job_id"
