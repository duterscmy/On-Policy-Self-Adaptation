#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/bernoulli/rollout_data/eval_0.pt}"
export OUTPUT="${OUTPUT:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis/scores/bernoulli_rollouts_vanilla.pt}"
export MODEL_PATH="${MODEL_PATH:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b/model_only_hf/step_0000119}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

PORT="${PORT:-$((27000 + ${SLURM_JOB_ID:-0} % 15000))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="${SERVER_LOG:-$OPSA_ROOT/logs/q4b-case-vanilla-score-${SLURM_JOB_ID:-manual}-server.log}"
SERVER_PID=""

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

[[ -f "$SOURCE_DUMP" ]] || { echo "ERROR: missing $SOURCE_DUMP" >&2; exit 1; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: missing $MODEL_PATH" >&2; exit 1; }
mkdir -p "$(dirname "$OUTPUT")" "$(dirname "$SERVER_LOG")"
cd "$SLIME_DIR"

python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp 1 \
  --context-length 40960 \
  --chunked-prefill-size 4096 \
  --mem-fraction-static 0.68 \
  --disable-cuda-graph \
  --attention-backend triton \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

waited=0
until curl -fsS --max-time 2 "$HEALTH" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 160 "$SERVER_LOG" >&2; exit 1; }
  (( waited < 900 )) || { tail -n 160 "$SERVER_LOG" >&2; exit 1; }
  sleep 5
  waited=$((waited + 5))
done

python3 scripts/score_rollout_policy_closeness.py \
  --source-dump "$SOURCE_DUMP" \
  --output "$OUTPUT" \
  --endpoint "$ENDPOINT" \
  --model-label vanilla \
  --model-path "$MODEL_PATH" \
  --top-k 20 \
  --top-k-positions 512 \
  --top-k-blocks 8 \
  --save-every 2

echo "VANILLA-ON-BERNOULLI SCORING COMPLETE: $OUTPUT"
