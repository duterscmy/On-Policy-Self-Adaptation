#!/usr/bin/env bash
set -euo pipefail

# Generate a controlled repeated-sampling dump for answer-level calibration.
# "4b" denotes the established Qwen3-1.7B student / Qwen3-4B teacher setting;
# every evaluated policy is a retained Qwen3-1.7B Hugging Face checkpoint.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

CAL_DATASET="${CAL_DATASET:-math500}"
CAL_SAMPLES="${CAL_SAMPLES:-8}"
EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-answer-calibration-${CAL_DATASET}-k${CAL_SAMPLES}-l${EVAL_MAX_RESPONSE_LEN}}"
TOKENIZER="$OPSA_ROOT/models/Qwen3-1.7B"

: "${SLURM_ARRAY_TASK_ID:?This runner must be launched as a Slurm array task}"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    KEY=base
    MODEL_PATH="$OPSA_ROOT/models/Qwen3-1.7B"
    ;;
  1)
    KEY=vanilla
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b/model_only_hf/step_0000119"
    ;;
  2)
    KEY=geometry
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b/model_only_hf/step_0000039"
    ;;
  3)
    KEY=bernoulli
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b/model_only_hf/step_0000039"
    ;;
  4)
    KEY=sure
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234/model_only_hf/step_0000139"
    ;;
  5)
    KEY=power_update_matched
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8/model_only_hf/step_0000119"
    ;;
  6)
    KEY=balanced
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-100-s1234-avg32/model_only_hf/step_0000039"
    ;;
  7)
    KEY=power_reference
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-paper-recipe-1500-s1234/model_only_hf/step_0001499"
    ;;
  *)
    echo "ERROR: unknown array index $SLURM_ARRAY_TASK_ID" >&2
    exit 2
    ;;
esac

case "$CAL_DATASET" in
  math500) DATA="$OPSA_ROOT/data/math-500/math-500.jsonl" ;;
  aime24) DATA="$OPSA_ROOT/data/aime-2024/aime-2024.jsonl" ;;
  *) echo "ERROR: unsupported CAL_DATASET=$CAL_DATASET" >&2; exit 2 ;;
esac

RESULT_DIR="$RESULT_ROOT/$KEY/rollout_data"
OUTPUT="$RESULT_DIR/eval_0.jsonl"
PORT="${PORT:-$((24000 + ${SLURM_JOB_ID:-0} % 16000 + SLURM_ARRAY_TASK_ID))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$RESULT_DIR/sglang-server.log"
SERVER_PID=""

[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: missing HF model: $MODEL_PATH" >&2; exit 1; }
[[ -f "$TOKENIZER/tokenizer_config.json" ]] || { echo "ERROR: missing tokenizer: $TOKENIZER" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "ERROR: missing dataset: $DATA" >&2; exit 1; }
mkdir -p "$RESULT_DIR"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

cd "$SLIME_DIR"
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp 1 \
  --context-length 40960 \
  --chunked-prefill-size 4096 \
  --mem-fraction-static 0.72 \
  --disable-cuda-graph \
  --attention-backend triton \
  --random-seed 42 \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

waited=0
until curl -fsS --max-time 2 "$HEALTH" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 160 "$SERVER_LOG" >&2; exit 1; }
  (( waited < 900 )) || { tail -n 160 "$SERVER_LOG" >&2; exit 1; }
  sleep 5
  waited=$((waited + 5))
done

python3 scripts/generate_math_calibration_sglang.py \
  --data "$DATA" \
  --output "$OUTPUT" \
  --endpoint "$ENDPOINT" \
  --tokenizer "$TOKENIZER" \
  --samples-per-problem "$CAL_SAMPLES" \
  --temperature 0.7 \
  --top-p 0.8 \
  --top-k 20 \
  --max-new-tokens "$EVAL_MAX_RESPONSE_LEN" \
  --seed 42

echo "ANSWER CALIBRATION EVAL COMPLETE: $KEY / $CAL_DATASET / K=$CAL_SAMPLES"
