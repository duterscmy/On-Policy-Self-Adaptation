#!/usr/bin/env bash
set -euo pipefail

# Score one shared Base rollout and the available method-specific rollouts.
# Array mapping: Base, Teacher, Vanilla, Geometry, Bernoulli, SuRe,
# update-matched PowerOPD, reference-recipe PowerOPD.
# Every model scores the fixed Base trajectory; Base/Teacher additionally score
# each new on-policy trajectory, while each trained policy scores its own.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-all-method-policy-closeness}"
export SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
export FIXED_SOURCE="${FIXED_SOURCE:-$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt}"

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
    OWN_METHOD=""
    ;;
  1)
    MODEL_LABEL=teacher
    MODEL_PATH="$OPSA_ROOT/models/Qwen3-4B-Instruct-2507"
    OWN_METHOD=""
    ;;
  2)
    MODEL_LABEL=vanilla
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b/model_only_hf/step_0000119"
    OWN_METHOD=""
    ;;
  3)
    MODEL_LABEL=geometry
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-gc-all-700-4b/model_only_hf/step_0000039"
    OWN_METHOD=geometry
    ;;
  4)
    MODEL_LABEL=bernoulli
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b/model_only_hf/step_0000039"
    OWN_METHOD=""
    ;;
  5)
    MODEL_LABEL=sure
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234/model_only_hf/step_0000139"
    OWN_METHOD=sure
    ;;
  6)
    MODEL_LABEL=power
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8/model_only_hf/step_0000119"
    OWN_METHOD=power_update_matched
    ;;
  7)
    MODEL_LABEL=power_reference
    MODEL_PATH="$OPSA_ROOT/outputs/qwen3-1.7b-opd-poweropd-a5-paper-recipe-1500-s1234/model_only_hf/step_0001499"
    OWN_METHOD=""
    ;;
  *)
    echo "ERROR: unknown array task $SLURM_ARRAY_TASK_ID" >&2
    exit 2
    ;;
esac

[[ -f "$FIXED_SOURCE" ]] || { echo "ERROR: missing $FIXED_SOURCE" >&2; exit 1; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: missing model $MODEL_PATH" >&2; exit 1; }
mkdir -p "$RESULT_DIR/scores_fixed" "$RESULT_DIR/scores_on_policy" "$OPSA_ROOT/logs"

PORT="${PORT:-$((25000 + ${SLURM_JOB_ID:-0} % 18000 + SLURM_ARRAY_TASK_ID))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$OPSA_ROOT/logs/q4b-all-close-${MODEL_LABEL}-${SLURM_JOB_ID:-manual}-server.log"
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

score_one() {
  source_dump="$1"
  output="$2"
  python3 scripts/score_rollout_policy_closeness.py \
    --source-dump "$source_dump" \
    --output "$output" \
    --endpoint "$ENDPOINT" \
    --model-label "$MODEL_LABEL" \
    --model-path "$MODEL_PATH" \
    --top-k 20 \
    --top-k-positions 256 \
    --top-k-blocks 4 \
    --save-every 2
}

# Clean fixed-state comparison: every policy sees exactly the Base prefixes.
score_one "$FIXED_SOURCE" "$RESULT_DIR/scores_fixed/${MODEL_LABEL}.pt"

# Reuse existing Vanilla/Bernoulli on-policy scores. Only the three missing
# methods are added here.
if [[ "$MODEL_LABEL" == base || "$MODEL_LABEL" == teacher ]]; then
  for method in geometry sure power_update_matched; do
    source_dump="$SOURCE_ROOT/$method/rollout_data/eval_0.pt"
    [[ -f "$source_dump" ]] || { echo "ERROR: missing $source_dump" >&2; exit 1; }
    score_one "$source_dump" "$RESULT_DIR/scores_on_policy/${method}_${MODEL_LABEL}.pt"
  done
elif [[ -n "$OWN_METHOD" ]]; then
  source_dump="$SOURCE_ROOT/$OWN_METHOD/rollout_data/eval_0.pt"
  [[ -f "$source_dump" ]] || { echo "ERROR: missing $source_dump" >&2; exit 1; }
  score_one "$source_dump" "$RESULT_DIR/scores_on_policy/${OWN_METHOD}_${MODEL_LABEL}.pt"
fi

echo "ALL-METHOD POLICY SCORE COMPLETE: $MODEL_LABEL"
