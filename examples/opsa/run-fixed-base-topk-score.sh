#!/usr/bin/env bash
set -euo pipefail

# Score one model on a shared set of fixed Base rollouts. Trained Megatron
# checkpoints are converted into node-local temporary HF weights and removed
# automatically at job exit; no persistent model copy is created.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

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
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

: "${SETTING:?SETTING must be q8d or deepseek7b}"
: "${RESULT_DIR:?RESULT_DIR is required}"
: "${SLURM_ARRAY_TASK_ID:?Run this script through its Slurm array submitter}"

MODEL_LABEL=""
MODEL_PATH=""
CHECKPOINT_ROOT=""
CHECKPOINT_STEP=""
ORIGIN_HF=""
SOURCE_DUMP=""

case "$SETTING" in
  q8d)
    ORIGIN_HF="$OPSA_ROOT/models/Qwen3-1.7B"
    SOURCE_DUMP="$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt"
    case "$SLURM_ARRAY_TASK_ID" in
      0) MODEL_LABEL=base; MODEL_PATH="$ORIGIN_HF" ;;
      1) MODEL_LABEL=teacher; MODEL_PATH="$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking" ;;
      2) MODEL_LABEL=vanilla; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-vanilla-60-s1234-avg8"; CHECKPOINT_STEP=59 ;;
      3) MODEL_LABEL=geometry; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-geometry-60-s1234-avg8"; CHECKPOINT_STEP=79 ;;
      4) MODEL_LABEL=bernoulli; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-bernoulli-60-s1234-avg8"; CHECKPOINT_STEP=119 ;;
      5) MODEL_LABEL=sure; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-sure-a1-200-s1234-avg8"; CHECKPOINT_STEP=99 ;;
      6) MODEL_LABEL=power; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-poweropd-a5-all-100-s1234-avg8"; CHECKPOINT_STEP=79 ;;
      *) echo "ERROR: invalid array index $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
    esac
    ;;
  deepseek7b)
    ORIGIN_HF="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B"
    SOURCE_DUMP="$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234/generated_base/rollout_data/eval_0.pt"
    case "$SLURM_ARRAY_TASK_ID" in
      0) MODEL_LABEL=base; MODEL_PATH="$ORIGIN_HF" ;;
      1) MODEL_LABEL=teacher; MODEL_PATH="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B" ;;
      2) MODEL_LABEL=vanilla; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16"; CHECKPOINT_STEP=99 ;;
      3) MODEL_LABEL=geometry; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-geometry-thinking-100-s1234-avg16"; CHECKPOINT_STEP=159 ;;
      4) MODEL_LABEL=bernoulli; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16"; CHECKPOINT_STEP=299 ;;
      5) MODEL_LABEL=sure; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-sure-a1-thinking-100-s1234-avg16"; CHECKPOINT_STEP=179 ;;
      6) MODEL_LABEL=power; CHECKPOINT_ROOT="$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-power-a5-thinking-200-s1234-avg16"; CHECKPOINT_STEP=159 ;;
      *) echo "ERROR: invalid array index $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
    esac
    ;;
  *)
    echo "ERROR: unsupported SETTING=$SETTING" >&2
    exit 2
    ;;
esac

[[ -f "$SOURCE_DUMP" ]] || { echo "ERROR: missing source dump: $SOURCE_DUMP" >&2; exit 1; }
[[ -f "$ORIGIN_HF/config.json" ]] || { echo "ERROR: missing origin model: $ORIGIN_HF" >&2; exit 1; }
mkdir -p "$RESULT_DIR/scores" "$RESULT_DIR/server_logs"
OUTPUT="$RESULT_DIR/scores/$MODEL_LABEL.pt"
if [[ -f "$OUTPUT" && -f "${OUTPUT%.pt}.json" ]]; then
  echo "TOP-K SCORE ALREADY COMPLETE: $SETTING/$MODEL_LABEL"
  exit 0
fi

SCRATCH_ROOT=""
SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
cleanup() {
  status=$?
  trap - EXIT INT TERM
  stop_server
  if [[ -n "$SCRATCH_ROOT" && -d "$SCRATCH_ROOT" ]]; then
    rm -rf -- "$SCRATCH_ROOT"
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

cd "$SLIME_DIR"
python3 -m py_compile scripts/score_fixed_rollout_topk.py scripts/analyze_fixed_rollout_topk.py

MODEL_RECORD_PATH="$MODEL_PATH"
if [[ -n "$CHECKPOINT_ROOT" ]]; then
  printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
  [[ -f "$checkpoint_dir/.metadata" && -f "$checkpoint_dir/metadata.json" ]] || {
    echo "ERROR: incomplete checkpoint: $checkpoint_dir" >&2
    exit 1
  }
  MODEL_RECORD_PATH="$checkpoint_dir"
  scratch_parent="${SLURM_TMPDIR:-/tmp}"
  SCRATCH_ROOT="$(mktemp -d -p "$scratch_parent" "fixed-topk-${SETTING}-${MODEL_LABEL}.XXXXXX")"
  MODEL_PATH="$SCRATCH_ROOT/model_hf"
  python3 tools/convert_torch_dist_to_hf_parallel.py \
    --input-dir "$checkpoint_dir" \
    --output-dir "$MODEL_PATH" \
    --origin-hf-dir "$ORIGIN_HF" \
    --vocab-size 151936 \
    --load-max-workers 1 \
    --save-max-workers 4
fi

[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: missing HF model: $MODEL_PATH" >&2; exit 1; }

PORT="${PORT:-$((24000 + (${SLURM_JOB_ID:-0} + SLURM_ARRAY_TASK_ID) % 18000))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$RESULT_DIR/server_logs/${MODEL_LABEL}-${SLURM_JOB_ID:-manual}.log"

python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp 1 \
  --context-length 40960 \
  --chunked-prefill-size 4096 \
  --mem-fraction-static 0.65 \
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

python3 scripts/score_fixed_rollout_topk.py \
  --source-dump "$SOURCE_DUMP" \
  --output "$OUTPUT" \
  --endpoint "$ENDPOINT" \
  --model-label "$MODEL_LABEL" \
  --model-path "$MODEL_RECORD_PATH" \
  --top-k 20 \
  --top-k-positions 256 \
  --top-k-blocks 4 \
  --save-every 2

echo "FIXED-BASE TOP-K SCORE COMPLETE: $SETTING/$MODEL_LABEL -> $OUTPUT"
