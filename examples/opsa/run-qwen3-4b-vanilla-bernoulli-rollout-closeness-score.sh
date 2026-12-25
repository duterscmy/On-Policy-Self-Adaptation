#!/usr/bin/env bash
set -euo pipefail

# One array task launches one SGLang model and scores the saved Vanilla and/or
# Bernoulli AIME24 rollouts. Expected allocation: one GH200 GPU.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness}"
export SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"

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

: "${SLURM_ARRAY_TASK_ID:?Run through the submission script as a Slurm array}"
case "$SLURM_ARRAY_TASK_ID" in
  0)
    MODEL_LABEL=base
    MODEL_PATH="$OPSA_ROOT/models/Qwen3-1.7B"
    METHODS=(vanilla bernoulli)
    ;;
  1)
    MODEL_LABEL=teacher
    MODEL_PATH="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
    METHODS=(vanilla bernoulli)
    ;;
  2)
    MODEL_LABEL=vanilla
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b/model_only_hf/step_0000119"
    METHODS=(vanilla)
    ;;
  3)
    MODEL_LABEL=bernoulli
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b/model_only_hf/step_0000039"
    METHODS=(bernoulli)
    ;;
  *)
    echo "ERROR: unknown array task $SLURM_ARRAY_TASK_ID" >&2
    exit 2
    ;;
esac

[[ -d "$MODEL_PATH" ]] || { echo "ERROR: missing model $MODEL_PATH" >&2; exit 1; }
for method in "${METHODS[@]}"; do
  [[ -f "$SOURCE_ROOT/$method/rollout_data/eval_0.pt" ]] || {
    echo "ERROR: missing source rollout for $method" >&2
    exit 1
  }
done
mkdir -p "$RESULT_DIR/scores" "$OPSA_ROOT/logs"

PORT="${PORT:-$((27000 + ${SLURM_JOB_ID:-0} % 18000 + SLURM_ARRAY_TASK_ID))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$OPSA_ROOT/logs/q4b-rollout-closeness-${MODEL_LABEL}-${SLURM_JOB_ID:-manual}-server.log"
SERVER_PID=""

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

cd "$SLIME_DIR"
python3 -m py_compile scripts/score_rollout_policy_closeness.py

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

for method in "${METHODS[@]}"; do
  python3 scripts/score_rollout_policy_closeness.py \
    --source-dump "$SOURCE_ROOT/$method/rollout_data/eval_0.pt" \
    --output "$RESULT_DIR/scores/${method}_${MODEL_LABEL}.pt" \
    --endpoint "$ENDPOINT" \
    --model-label "$MODEL_LABEL" \
    --model-path "$MODEL_PATH" \
    --top-k 20 \
    --top-k-positions 256 \
    --top-k-blocks 4 \
    --save-every 2
done

echo "ROLLOUT CLOSENESS SCORE COMPLETE: $MODEL_LABEL"
