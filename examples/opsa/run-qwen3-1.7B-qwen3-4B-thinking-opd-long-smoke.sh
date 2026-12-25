#!/usr/bin/env bash
set -euo pipefail

# Four-GPU, one-step long-CoT Vanilla OPD smoke:
# Qwen3-1.7B thinking student -> Qwen3-4B-Thinking-2507 teacher.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/Qwen3-1.7B}"
export STUDENT_MCORE="${STUDENT_MCORE:-$OPSA_ROOT/models/Qwen3-1.7B_torch_dist}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Qwen3-4B-Thinking-2507}"

for path in "$STUDENT_HF/config.json" "$STUDENT_MCORE/latest_checkpointed_iteration.txt" "$TEACHER_HF/config.json"; do
  [[ -f "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done

export HF_CKPT="$STUDENT_HF"
export MCORE_CKPT="$STUDENT_MCORE"
export OPD_TEACHER_MODEL="$TEACHER_HF"
export METHOD=opd
export OPD_LOSS_TYPE=vanilla
export OPD_TOKEN_FILTER=all
export OPD_DIAGNOSTICS_INTERVAL=1
export RUN_NAME="qwen3-1.7b-qwen3-4b-thinking-vanilla-long-smoke-${SLURM_JOB_ID:-manual}"
export SAVE_DIR="${SLURM_TMPDIR:-/tmp}/$RUN_NAME"
export LOG_FILE="$OPSA_ROOT/logs/$RUN_NAME.log"
export PROMPT_DATA="$OPSA_ROOT/data/dapo-math-17k/smoke-8.jsonl"

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export TP_SIZE=1
export ROLLOUT_GPUS_PER_ENGINE=1
export NUM_ROLLOUT=1
export ROLLOUT_BATCH_SIZE=2
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=2
# Match long-horizon Qwen3 thinking OPD work: 16,384 training tokens.
# The separate benchmark evaluation budget will be 38,912 tokens.
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-16384}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-20000}"
export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.6}"
export ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
export ROLLOUT_TOP_K="${ROLLOUT_TOP_K:-20}"
export RUN_EVAL=0
export SAVE_INTERVAL=1
export RETAIN_BEST_AND_LAST=0
export NO_SAVE_OPTIM=1
export DISABLE_THINKING=0

export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.25}"
export OPD_TEACHER_GPU_SLOT=2
export OPD_TEACHER_TP=1
export OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.25}"
export OPD_TEACHER_CHUNKED_PREFILL_SIZE="${OPD_TEACHER_CHUNKED_PREFILL_SIZE:-2048}"
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200
export OPD_TEACHER_LOG="$OPSA_ROOT/logs/qwen3-4b-thinking-2507-teacher-smoke-${SLURM_JOB_ID:-manual}.log"

exec bash "$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
