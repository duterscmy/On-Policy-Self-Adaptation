#!/usr/bin/env bash
set -euo pipefail

# Evaluate the three Qwen teachers, the Qwen student, and the native-thinking
# DeepSeek-R1-Distill teacher/student pair on MBPP+ with four samples per task.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/mbpp-plus-k4-base-models-evalplus-v031}"
RUNNER="$SLIME_DIR/examples/opsa/run-mbpp-plus-hf-eval.sh"
MANIFEST="$OPSA_ROOT/data/mbpp-plus/evalplus-manifest.jsonl"
QWEN_DATA="$OPSA_ROOT/data/mbpp-plus/mbpp-plus-eval.jsonl"
DEEPSEEK_DATA="$OPSA_ROOT/data/mbpp-plus/mbpp-plus-deepseek-r1-thinking.jsonl"
DEEPSEEK_TOKENIZER="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable: $RUNNER" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "ERROR: missing manifest: $MANIFEST" >&2; exit 1; }
[[ -f "$QWEN_DATA" ]] || { echo "ERROR: missing Qwen MBPP+ data: $QWEN_DATA" >&2; exit 1; }
mkdir -p "$RESULT_ROOT" "$OPSA_ROOT/logs"

prep_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=16G --time=00:30:00 \
  --job-name=mbpp-ds-prep --output="$OPSA_ROOT/logs/%x-%j.log" \
  --wrap="source \"$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate opsa-slime && python3 \"$SLIME_DIR/scripts/prepare_mbpp_plus_eval_data.py\" --manifest \"$MANIFEST\" --output \"$DEEPSEEK_DATA\" --tokenizer \"$DEEPSEEK_TOKENIZER\" --prompt-style deepseek_r1_thinking")"
echo "DeepSeek prompt preparation job=$prep_job"

submit_eval() {
  local label="$1"
  local model_path="$2"
  local max_response_len="$3"
  local data="$4"
  local temperature="$5"
  local top_p="$6"
  local top_k="$7"
  local dependency="$8"
  local result_dir="$RESULT_ROOT/$label"
  local job_id

  [[ -f "$model_path/config.json" ]] || { echo "ERROR: missing model: $model_path" >&2; exit 1; }
  [[ ! -e "$result_dir" ]] || { echo "ERROR: refusing to overwrite: $result_dir" >&2; exit 1; }
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 \
    --cpus-per-task=32 --mem=128G --time="$TIME_LIMIT" \
    --dependency="afterok:$dependency" \
    --job-name="mb-${label}" --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="ALL,RUN_ID=$label,MODEL_PATH=$model_path,RESULT_DIR=$result_dir,MBPP_PLUS_DATA=$data,N_SAMPLES_PER_EVAL_PROMPT=4,EVAL_MAX_RESPONSE_LEN=$max_response_len,EVAL_TEMPERATURE=$temperature,EVAL_TOP_P=$top_p,EVAL_TOP_K=$top_k,SGLANG_CONTEXT_LENGTH=40960" \
    "$RUNNER")"
  printf '%s\tmax_len=%s\tjob=%s\n' "$label" "$max_response_len" "$job_id"
}

# Qwen models: established non-thinking decoding setup.
submit_eval qwen3-4b-teacher \
  "$OPSA_ROOT/models/Qwen3-4B-Instruct-2507" 32618 "$QWEN_DATA" 0.7 0.8 20 "$prep_job"
submit_eval qwen3-8b-teacher \
  "$OPSA_ROOT/models/Qwen3-8B" 32618 "$QWEN_DATA" 0.7 0.8 20 "$prep_job"
submit_eval qwen3-8b-rl-teacher \
  "$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking" 38912 "$QWEN_DATA" 0.7 0.8 20 "$prep_job"
submit_eval qwen3-1p7b-student \
  "$OPSA_ROOT/models/Qwen3-1.7B" 32618 "$QWEN_DATA" 0.7 0.8 20 "$prep_job"

# DeepSeek-R1-Distill models: native thinking and the established 0.6/0.95 setup.
submit_eval deepseek-r1-distill-qwen-7b-teacher \
  "$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B" 32618 "$DEEPSEEK_DATA" 0.6 0.95 -1 "$prep_job"
submit_eval deepseek-r1-distill-qwen-1p5b-student \
  "$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B" 32618 "$DEEPSEEK_DATA" 0.6 0.95 -1 "$prep_job"

echo "Submitted six MBPP+ evaluations under $RESULT_ROOT"
