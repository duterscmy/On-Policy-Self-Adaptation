#!/usr/bin/env bash
set -euo pipefail

# Rescore one shared set of Base-student trajectories with Geometry, SuRe,
# and update-matched PowerOPD. No responses are regenerated.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="$OPSA_ROOT/slime-upstream"
export SGLANG_DIR="$OPSA_ROOT/sglang"
export MEGATRON_DIR="$OPSA_ROOT/Megatron-LM"
export SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed}"
export ORIGIN_HF="$OPSA_ROOT/models/Qwen3-1.7B"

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

GEOMETRY_MODEL="$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b/model_only_hf/step_0000039"
SURE_MODEL="$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234/model_only_hf/step_0000139"
POWER_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8"
POWER_SOURCE="$POWER_ROOT/iter_0000119"
POWER_MODEL="$POWER_ROOT/model_only_hf/step_0000119"
CONVERTER="$SLIME_DIR/tools/convert_torch_dist_to_hf_parallel.py"

[[ -f "$SOURCE_DUMP" ]] || { echo "ERROR: missing $SOURCE_DUMP" >&2; exit 1; }
[[ -f "$GEOMETRY_MODEL/config.json" ]] || { echo "ERROR: missing $GEOMETRY_MODEL" >&2; exit 1; }
[[ -f "$SURE_MODEL/config.json" ]] || { echo "ERROR: missing $SURE_MODEL" >&2; exit 1; }
mkdir -p "$RESULT_DIR" "$OPSA_ROOT/logs" "$POWER_ROOT/model_only_hf"

cd "$SLIME_DIR"
python3 -m py_compile scripts/score_saved_rollouts_with_sglang.py

if [[ ! -f "$POWER_MODEL/model.safetensors.index.json" ]]; then
  [[ -f "$POWER_SOURCE/.metadata" ]] || { echo "ERROR: missing $POWER_SOURCE" >&2; exit 1; }
  temporary="$POWER_ROOT/model_only_hf/.step_0000119.tmp-${SLURM_JOB_ID:-manual}"
  [[ ! -e "$temporary" ]] || { echo "ERROR: temporary output already exists: $temporary" >&2; exit 1; }
  python3 "$CONVERTER" \
    --input-dir "$POWER_SOURCE" \
    --output-dir "$temporary" \
    --origin-hf-dir "$ORIGIN_HF" \
    --vocab-size 151936 \
    --load-max-workers 1 \
    --save-max-workers 4
  [[ ! -e "$POWER_MODEL" ]] || { echo "ERROR: incomplete PowerOPD model path exists: $POWER_MODEL" >&2; exit 1; }
  mv "$temporary" "$POWER_MODEL"
fi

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
  exit "$status"
}
trap cleanup EXIT INT TERM

score_model() {
  key="$1"
  label="$2"
  model="$3"
  output="$4"
  if [[ -f "${output%.pt}.json" && -f "$output" ]]; then
    echo "ALREADY COMPLETE: $key -> $output"
    return
  fi
  port=$((25000 + (${SLURM_JOB_ID:-0} + $5) % 20000))
  endpoint="http://127.0.0.1:$port/generate"
  health="http://127.0.0.1:$port/health_generate"
  server_log="$OPSA_ROOT/logs/fixed-confidence-${key}-${SLURM_JOB_ID:-manual}-server.log"

  CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
    --model-path "$model" \
    --host 127.0.0.1 \
    --port "$port" \
    --tp 1 \
    --context-length 40960 \
    --chunked-prefill-size 4096 \
    --mem-fraction-static 0.70 \
    --disable-cuda-graph \
    --attention-backend triton \
    >"$server_log" 2>&1 &
  SERVER_PID=$!

  waited=0
  until curl -fsS --max-time 2 "$health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 120 "$server_log" >&2; exit 1; }
    (( waited < 900 )) || { tail -n 120 "$server_log" >&2; exit 1; }
    sleep 5
    waited=$((waited + 5))
  done

  python3 scripts/score_saved_rollouts_with_sglang.py \
    --source-dump "$SOURCE_DUMP" \
    --output "$output" \
    --endpoint "$endpoint" \
    --label "$label" \
    --model "$model" \
    --save-every 5
  stop_server
  echo "FIXED-STATE SCORE COMPLETE: $key -> $output"
}

score_model geometry geometry "$GEOMETRY_MODEL" "$RESULT_DIR/fixed_base_scored_by_geometry_step39.pt" 1
score_model sure sure "$SURE_MODEL" "$RESULT_DIR/fixed_base_scored_by_sure_step139.pt" 2
score_model power power_update_matched "$POWER_MODEL" "$RESULT_DIR/fixed_base_scored_by_power_a5_update_matched_step119.pt" 3

echo "ALL ADDITIONAL FIXED-STATE SCORES COMPLETE"
