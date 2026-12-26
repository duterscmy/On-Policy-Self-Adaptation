#!/usr/bin/env bash
set -euo pipefail

# Rescore the saved base-student AIME24 trajectories with the initial student
# itself, using the same fixed-token SGLang prefill path as the teachers
# (plain log_softmax of the raw logits: T=1, no top-p/top-k truncation), then
# rerun the teacher-dependent signal analysis with that p_S.
# The sampler-reported rollout_log_probs in the dump were produced under
# temperature 0.7 / top-p 0.8 / top-k 20 and are not the raw model probability.
# Expected allocation: one GH200 GPU.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/base/rollout_data/eval_0.pt}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal}"
STUDENT_MODEL="${STUDENT_MODEL:-$OPSA_ROOT/models/Qwen3-1.7B}"
LABEL=student_t1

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

[[ -f "$SOURCE_DUMP" ]] || { echo "ERROR: missing $SOURCE_DUMP" >&2; exit 1; }
[[ -d "$STUDENT_MODEL" ]] || { echo "ERROR: missing $STUDENT_MODEL" >&2; exit 1; }
for key in teacher4b teacher8b_rl; do
  [[ -f "$RESULT_DIR/${key}_scores.pt" ]] || { echo "ERROR: missing $RESULT_DIR/${key}_scores.pt" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs"

PORT="${PORT:-$((25000 + ${SLURM_JOB_ID:-0} % 20000))}"
ENDPOINT="http://127.0.0.1:$PORT/generate"
HEALTH="http://127.0.0.1:$PORT/health_generate"
SERVER_LOG="$OPSA_ROOT/logs/teacher-signal-${LABEL}-${SLURM_JOB_ID:-manual}-server.log"
OUTPUT="$RESULT_DIR/${LABEL}_scores.pt"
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
python3 -m py_compile \
  scripts/score_saved_rollouts_with_sglang.py \
  scripts/analyze_teacher_dependent_opd_signal.py

CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path "$STUDENT_MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp 1 \
  --context-length 40960 \
  --chunked-prefill-size 4096 \
  --mem-fraction-static 0.70 \
  --disable-cuda-graph \
  --attention-backend triton \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

waited=0
until curl -fsS --max-time 2 "$HEALTH" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 120 "$SERVER_LOG" >&2; exit 1; }
  (( waited < 900 )) || { tail -n 120 "$SERVER_LOG" >&2; exit 1; }
  sleep 5
  waited=$((waited + 5))
done

python3 scripts/score_saved_rollouts_with_sglang.py \
  --source-dump "$SOURCE_DUMP" \
  --output "$OUTPUT" \
  --endpoint "$ENDPOINT" \
  --label "$LABEL" \
  --model "$STUDENT_MODEL" \
  --save-every 5

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""

python3 scripts/analyze_teacher_dependent_opd_signal.py \
  --source-dump "$SOURCE_DUMP" \
  --teacher-4b-scores "$RESULT_DIR/teacher4b_scores.pt" \
  --teacher-8b-rl-scores "$RESULT_DIR/teacher8b_rl_scores.pt" \
  --student-scores "$OUTPUT" \
  --student-scores-label "$LABEL" \
  --tokenizer "$STUDENT_MODEL" \
  --output-dir "$RESULT_DIR/analysis_student_t1"

echo "STUDENT T=1 RESCORE AND ANALYSIS COMPLETE: $RESULT_DIR/analysis_student_t1"
