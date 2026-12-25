#!/usr/bin/env bash
set -euo pipefail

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

: "${RUN_ID:?RUN_ID is required}"
: "${MODEL_PATH:?MODEL_PATH is required}"
: "${RESULT_DIR:?RESULT_DIR is required}"

DATA="${MBPP_PLUS_DATA:-$OPSA_ROOT/data/mbpp-plus/mbpp-plus-eval.jsonl}"
SAMPLES_PER_TASK="${N_SAMPLES_PER_EVAL_PROMPT:-4}"
MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
TEMPERATURE="${EVAL_TEMPERATURE:-0.7}"
TOP_P="${EVAL_TOP_P:-0.8}"
TOP_K="${EVAL_TOP_K:-20}"
CONTEXT_LENGTH="${SGLANG_CONTEXT_LENGTH:-40960}"
PORT="${PORT:-$((24000 + ${SLURM_JOB_ID:-0} % 16000))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$RESULT_DIR/sglang-server.log"
SERVER_PID=""

[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: missing HF model: $MODEL_PATH" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "ERROR: missing MBPP+ data: $DATA" >&2; exit 1; }
if [[ -f "$RESULT_DIR/summary.json" ]]; then
  echo "MBPP+ evaluation already complete: $RESULT_DIR/summary.json"
  exit 0
fi
mkdir -p "$RESULT_DIR"

cleanup() {
  status=$?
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
  --context-length "$CONTEXT_LENGTH" \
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

python3 scripts/generate_mbpp_plus_sglang.py \
  --data "$DATA" \
  --output "$RESULT_DIR/raw-samples.jsonl" \
  --endpoint "$ENDPOINT" \
  --samples-per-task "$SAMPLES_PER_TASK" \
  --temperature "$TEMPERATURE" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --max-new-tokens "$MAX_RESPONSE_LEN" \
  --seed 42

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""

RESULT_DIR="$RESULT_DIR" RAW_SAMPLES="$RESULT_DIR/raw-samples.jsonl" \
  SAMPLES_PER_TASK="$SAMPLES_PER_TASK" \
  "$SLIME_DIR/examples/opsa/score-mbpp-plus-evalplus.sh"

echo "MBPP+ HF evaluation complete: $RUN_ID"
