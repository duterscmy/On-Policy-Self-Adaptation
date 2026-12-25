#!/usr/bin/env bash
set -euo pipefail

# Qwen3-8B-DAPO-iter449-disable-thinking teacher evaluation.
# AIME24/AIME25/HMMT25/AMC23 use 8 samples per prompt; MATH500 uses 1.
# Qwen3 recommends a 38,912-token output cap for competition benchmarks.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PREP="$SLIME_DIR/examples/opsa/prepare-qwen3-8B-eval.sh"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
HF_CKPT="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking"
MCORE_CKPT="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking_torch_dist"
MODEL_ARGS_SCRIPT="$SLIME_DIR/scripts/models/qwen3-8B.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUN_ID="qwen3-8b-dapo-iter449-teacher-nothink-r38912"

for script in "$PREP" "$RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
[[ -f "$HF_CKPT/config.json" ]] || { echo "ERROR: missing $HF_CKPT/config.json" >&2; exit 1; }
[[ -f "$MODEL_ARGS_SCRIPT" ]] || { echo "ERROR: missing $MODEL_ARGS_SCRIPT" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

prep_job="$(
  sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=02:00:00 \
    --job-name=q8d-teacher-convert \
    --output="$OPSA_ROOT/logs/qwen3-8b-dapo-teacher-convert-%j.log" \
    --export="ALL,HF_CKPT=$HF_CKPT,MCORE_CKPT=$MCORE_CKPT,MODEL_ARGS_SCRIPT=$MODEL_ARGS_SCRIPT" \
    "$PREP"
)"

common_export="ALL,RUN_ID=$RUN_ID,BASE_MODEL=1,HF_CKPT=$HF_CKPT,MCORE_CKPT=$MCORE_CKPT,MODEL_ARGS_SCRIPT=$MODEL_ARGS_SCRIPT,DISABLE_THINKING=1,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.65"

suite_job="$(
  sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
    --dependency="afterok:$prep_job" \
    --job-name=q8d-teacher-a8 \
    --output="$OPSA_ROOT/logs/qwen3-8b-dapo-teacher-a8-r38912-%j.log" \
    --export="$common_export,EVAL_SUITE=base32,N_SAMPLES_PER_EVAL_PROMPT=8" \
    "$RUNNER"
)"

math_job="$(
  sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=04:00:00 \
    --dependency="afterok:$prep_job" \
    --job-name=q8d-teacher-math \
    --output="$OPSA_ROOT/logs/qwen3-8b-dapo-teacher-math500-r38912-%j.log" \
    --export="$common_export,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=1" \
    "$RUNNER"
)"

printf 'conversion=%s\n' "$prep_job"
printf 'aime24_aime25_hmmt25_amc23_avg8=%s dependency=afterok:%s\n' "$suite_job" "$prep_job"
printf 'math500_single_sample=%s dependency=afterok:%s\n' "$math_job" "$prep_job"
