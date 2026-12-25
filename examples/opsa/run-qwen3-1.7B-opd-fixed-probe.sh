#!/usr/bin/env bash
set -euo pipefail

# Fixed-trajectory probe for the second Bernoulli OPD seed.
# Expected allocation: 2 actor GPUs + 2 rollout GPUs on one GH200 node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export HF_CKPT="${HF_CKPT:-$OPSA_ROOT/models/Qwen3-1.7B}"
export MCORE_CKPT="${MCORE_CKPT:-$OPSA_ROOT/models/Qwen3-1.7B_torch_dist}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/Qwen3-4B-Instruct-2507}"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/qwen3-1.7B.sh}"
export EVAL_DATA="${EVAL_DATA:-$OPSA_ROOT/data/aime-2024/aime-2024.jsonl}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-200-s5678}"
export PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/opd-fixed-probe-s5678}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

: "${PROBE_TARGET:?PROBE_TARGET must be base or step<integer>}"
case "$PROBE_TARGET" in
  base)
    CHECKPOINT_STEP=""
    LOAD_PATH="$MCORE_CKPT"
    ;;
  step[0-9]*)
    CHECKPOINT_STEP="${PROBE_TARGET#step}"
    LOAD_PATH="$CHECKPOINT_ROOT"
    ;;
  *)
    echo "ERROR: unsupported PROBE_TARGET=$PROBE_TARGET" >&2
    exit 2
    ;;
esac

ACTOR_GPUS="${ACTOR_GPUS:-2}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-2}"
N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-4}"
EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.7}"
EVAL_TOP_P="${EVAL_TOP_P:-0.8}"
EVAL_TOP_K="${EVAL_TOP_K:-20}"
ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.4}"
DISABLE_THINKING="${DISABLE_THINKING:-1}"
SEED="${SEED:-5678}"
ROLLOUT_SEED="${ROLLOUT_SEED:-43}"
OPD_TEACHER_GPU_SLOT="${OPD_TEACHER_GPU_SLOT:-2}"
OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.25}"
OPD_TEACHER_CHUNKED_PREFILL_SIZE="${OPD_TEACHER_CHUNKED_PREFILL_SIZE:-4096}"
OPD_TEACHER_DISABLE_CUDA_GRAPH="${OPD_TEACHER_DISABLE_CUDA_GRAPH:-0}"
OPD_TEACHER_PORT="${OPD_TEACHER_PORT:-$((30000 + ${SLURM_JOB_ID:-0} % 10000))}"
OPD_TEACHER_URL="http://127.0.0.1:$OPD_TEACHER_PORT/generate"
OPD_TEACHER_HEALTH_URL="http://127.0.0.1:$OPD_TEACHER_PORT/health_generate"
OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/opd-fixed-probe-teacher-${PROBE_TARGET}-${SLURM_JOB_ID:-manual}.log}"
OPD_FIXED_PROBE_CONCURRENCY="${OPD_FIXED_PROBE_CONCURRENCY:-4}"
OPD_FIXED_PROBE_TOPK="${OPD_FIXED_PROBE_TOPK:-0}"
OPD_FIXED_PROBE_SOURCE_DUMP="${OPD_FIXED_PROBE_SOURCE_DUMP:-}"
OPD_FIXED_PROBE_SCORE_OUTPUT="${OPD_FIXED_PROBE_SCORE_OUTPUT:-}"
OPD_FIXED_PROBE_RESCORE_TEACHER="${OPD_FIXED_PROBE_RESCORE_TEACHER:-1}"
LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/opd-fixed-probe-${PROBE_TARGET}-${SLURM_JOB_ID:-manual}.log}"
DEBUG_DUMP="$PROBE_DIR/generated_${PROBE_TARGET}/rollout_data/{rollout_id}.pt"

for path in "$SLIME_DIR" "$SGLANG_DIR" "$MEGATRON_DIR" "$HF_CKPT" "$MCORE_CKPT" "$OPD_TEACHER_MODEL"; do
  [[ -e "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done
[[ -f "$EVAL_DATA" ]] || { echo "ERROR: missing $EVAL_DATA" >&2; exit 1; }
[[ "$DISABLE_THINKING" == "0" || "$DISABLE_THINKING" == "1" ]] || {
  echo "ERROR: DISABLE_THINKING must be 0 or 1" >&2
  exit 1
}
[[ "$OPD_TEACHER_DISABLE_CUDA_GRAPH" == "0" || "$OPD_TEACHER_DISABLE_CUDA_GRAPH" == "1" ]] || {
  echo "ERROR: OPD_TEACHER_DISABLE_CUDA_GRAPH must be 0 or 1" >&2
  exit 1
}
if [[ -n "$CHECKPOINT_STEP" ]]; then
  printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
  [[ -d "$checkpoint_dir" ]] || { echo "ERROR: missing $checkpoint_dir" >&2; exit 1; }
fi
if [[ -n "$OPD_FIXED_PROBE_SOURCE_DUMP" ]]; then
  [[ -f "$OPD_FIXED_PROBE_SOURCE_DUMP" ]] || { echo "ERROR: missing $OPD_FIXED_PROBE_SOURCE_DUMP" >&2; exit 1; }
  [[ -n "$OPD_FIXED_PROBE_SCORE_OUTPUT" ]] || { echo "ERROR: score output is required for rescoring" >&2; exit 1; }
fi

VISIBLE_GPUS="$(nvidia-smi -L | wc -l)"
(( VISIBLE_GPUS >= ACTOR_GPUS + ROLLOUT_GPUS )) || { echo "ERROR: four visible GPUs are required" >&2; exit 1; }
(( ACTOR_GPUS == 2 && ROLLOUT_GPUS == 2 )) || { echo "ERROR: probe requires 2 actor + 2 rollout GPUs" >&2; exit 1; }

mkdir -p "$OPSA_ROOT/logs" "$PROBE_DIR/generated_${PROBE_TARGET}/rollout_data"
OPD_TEACHER_PID=""

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n "$OPD_TEACHER_PID" ]] && kill -0 "$OPD_TEACHER_PID" 2>/dev/null; then
    kill "$OPD_TEACHER_PID" 2>/dev/null
    wait "$OPD_TEACHER_PID" 2>/dev/null
  fi
  ray stop --force >/dev/null 2>&1
  exit "$status"
}
trap cleanup EXIT INT TERM

resolve_visible_gpu() {
  local logical_slot="$1"
  local visible_devices="${CUDA_VISIBLE_DEVICES:-}"
  local -a devices
  if [[ -z "$visible_devices" ]]; then
    printf '%s\n' "$logical_slot"
    return
  fi
  IFS=',' read -r -a devices <<< "$visible_devices"
  printf '%s\n' "${devices[$logical_slot]}"
}

teacher_device="$(resolve_visible_gpu "$OPD_TEACHER_GPU_SLOT")"
TEACHER_ARGS=(
  python3 -m sglang.launch_server
  --model-path "$OPD_TEACHER_MODEL" \
  --host 127.0.0.1 \
  --port "$OPD_TEACHER_PORT" \
  --tp 1 \
  --chunked-prefill-size "$OPD_TEACHER_CHUNKED_PREFILL_SIZE" \
  --mem-fraction-static "$OPD_TEACHER_MEM_FRACTION" \
  --attention-backend triton
)
if [[ "$OPD_TEACHER_DISABLE_CUDA_GRAPH" == "1" ]]; then
  TEACHER_ARGS+=(--disable-cuda-graph)
fi
CUDA_VISIBLE_DEVICES="$teacher_device" "${TEACHER_ARGS[@]}" \
  >"$OPD_TEACHER_LOG" 2>&1 &
OPD_TEACHER_PID=$!

waited=0
until curl -fsS --max-time 2 "$OPD_TEACHER_HEALTH_URL" >/dev/null 2>&1; do
  kill -0 "$OPD_TEACHER_PID" 2>/dev/null || { tail -n 80 "$OPD_TEACHER_LOG" >&2; exit 1; }
  (( waited < 600 )) || { tail -n 80 "$OPD_TEACHER_LOG" >&2; exit 1; }
  sleep 5
  waited=$((waited + 5))
done

echo "========== OPD fixed probe =========="
echo "target:                $PROBE_TARGET"
echo "checkpoint:            ${CHECKPOINT_STEP:-base}"
echo "seed / rollout seed:   $SEED / $ROLLOUT_SEED"
echo "samples per prompt:    $N_SAMPLES_PER_EVAL_PROMPT"
echo "temperature/top-p/k:   $EVAL_TEMPERATURE / $EVAL_TOP_P / $EVAL_TOP_K"
echo "fixed source:          ${OPD_FIXED_PROBE_SOURCE_DUMP:-none}"
echo "score top-k:           $OPD_FIXED_PROBE_TOPK (0=off)"
echo "actor / rollout GPUs:  $ACTOR_GPUS / $ROLLOUT_GPUS"
if [[ "$DISABLE_THINKING" == "1" ]]; then
  echo "thinking:              disabled"
else
  echo "thinking:              enabled/native"
fi
echo "output:                $PROBE_DIR"
echo "====================================="

cd "$SLIME_DIR"
source "$MODEL_ARGS_SCRIPT"

CKPT_ARGS=(
  --hf-checkpoint "$HF_CKPT"
  --ref-load "$MCORE_CKPT"
  --load "$LOAD_PATH"
  --no-load-optim
  --no-load-rng
  --start-rollout-id 0
)
if [[ -n "$CHECKPOINT_STEP" ]]; then
  CKPT_ARGS+=(--ckpt-step "$CHECKPOINT_STEP")
fi

ROLLOUT_ARGS=(
  --apply-chat-template
  --num-rollout 0
  --rollout-batch-size 64
  --n-samples-per-prompt 1
  --rollout-max-response-len 12000
  --rollout-temperature 1.0
  --rollout-top-k -1
  --rollout-top-p 1.0
  --global-batch-size 64
)
if [[ "$DISABLE_THINKING" == "1" ]]; then
  ROLLOUT_ARGS+=(--disable-thinking)
fi

EVAL_ARGS=(
  --eval-interval 1
  --eval-prompt-data aime24 "$EVAL_DATA"
  --eval-input-key prompt
  --eval-label-key label
  --n-samples-per-eval-prompt "$N_SAMPLES_PER_EVAL_PROMPT"
  --eval-max-response-len "$EVAL_MAX_RESPONSE_LEN"
  --eval-top-p "$EVAL_TOP_P"
  --eval-temperature "$EVAL_TEMPERATURE"
  --eval-top-k "$EVAL_TOP_K"
  --eval-rm-type math
  --log-passrate
  --eval-function-path slime.rollout.opd_fixed_probe.generate_rollout
  --save-debug-rollout-data "$DEBUG_DUMP"
)

PERF_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu 16384
)

MISC_ARGS=(
  --seed "$SEED"
  --rollout-seed "$ROLLOUT_SEED"
  --log-interval 1
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --rm-url "$OPD_TEACHER_URL"
)

ray stop --force >/dev/null 2>&1 || true
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DASHBOARD_PORT="${DASHBOARD_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 10000))}"
ray start \
  --head \
  --node-ip-address="$MASTER_ADDR" \
  --num-gpus="$VISIBLE_GPUS" \
  --disable-usage-stats \
  --dashboard-host=127.0.0.1 \
  --dashboard-port="$DASHBOARD_PORT"

RUNTIME_ENV_JSON="$(printf '{"env_vars":{"PYTHONPATH":"%s","CUDA_HOME":"%s","CUDA_PATH":"%s","LD_LIBRARY_PATH":"%s","CUDA_DEVICE_MAX_CONNECTIONS":"1","TOKENIZERS_PARALLELISM":"false","OPD_FIXED_PROBE_TARGET":"%s","OPD_FIXED_PROBE_SOURCE_DUMP":"%s","OPD_FIXED_PROBE_SCORE_OUTPUT":"%s","OPD_FIXED_PROBE_CONCURRENCY":"%s","OPD_FIXED_PROBE_TOPK":"%s","OPD_FIXED_PROBE_RESCORE_TEACHER":"%s"}}' \
  "$PYTHONPATH" "$CUDA_HOME" "$CUDA_PATH" "$LD_LIBRARY_PATH" "$PROBE_TARGET" "$OPD_FIXED_PROBE_SOURCE_DUMP" "$OPD_FIXED_PROBE_SCORE_OUTPUT" "$OPD_FIXED_PROBE_CONCURRENCY" "$OPD_FIXED_PROBE_TOPK" "$OPD_FIXED_PROBE_RESCORE_TEACHER")"

set -x
ray job submit \
  --address="http://127.0.0.1:$DASHBOARD_PORT" \
  --runtime-env-json="$RUNTIME_ENV_JSON" \
  -- python3 train.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "$ACTOR_GPUS" \
  --rollout-num-gpus "$ROLLOUT_GPUS" \
  --num-gpus-per-node "$VISIBLE_GPUS" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  --advantage-estimator grpo \
  --kl-coef 0 \
  --entropy-coef 0 \
  "${PERF_ARGS[@]}" \
  --rollout-num-gpus-per-engine 1 \
  --sglang-mem-fraction-static "$ROLLOUT_MEM_FRACTION" \
  --sglang-attention-backend triton \
  "${MISC_ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"
set +x

echo "FIXED PROBE FINISHED: $PROBE_TARGET"
echo "Log: $LOG_FILE"
