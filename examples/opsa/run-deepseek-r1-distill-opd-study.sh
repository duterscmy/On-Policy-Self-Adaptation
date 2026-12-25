#!/usr/bin/env bash
set -euo pipefail

# Four-GPU DeepSeek-R1-Distill OPD study on Arrhenius.
# Expected allocation: 2 actor GPUs + 2 rollout GPUs on one GH200 node.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"

export HF_CKPT="${HF_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export MCORE_CKPT="${MCORE_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B_torch_dist}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B}"
export MODEL_ARGS_SCRIPT="scripts/models/deepseek-r1-distill-qwen-1.5B.sh"
export DISABLE_THINKING=0

export METHOD=opd
export OPD_LOSS_TYPE="${OPD_LOSS_TYPE:-vanilla}"
export OPD_TOKEN_FILTER="${OPD_TOKEN_FILTER:-all}"
export OPD_DIAGNOSTICS_INTERVAL="${OPD_DIAGNOSTICS_INTERVAL:-20}"
export RUN_NAME="${RUN_NAME:-deepseek-r1-distill-opd-${OPD_LOSS_TYPE}-200-s1234}"
export SAVE_DIR="${SAVE_DIR:-$OPSA_ROOT/outputs/$RUN_NAME}"
export LOG_FILE="${LOG_FILE:-$OPSA_ROOT/logs/$RUN_NAME-${SLURM_JOB_ID:-manual}.log}"
export PROMPT_DATA="${PROMPT_DATA:-$OPSA_ROOT/data/dapo-math-17k/dapo-math-17k.jsonl}"
export EVAL_DATA="${EVAL_DATA:-$OPSA_ROOT/data/aime-2024/aime-2024.jsonl}"

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export TP_SIZE=1
export ROLLOUT_GPUS_PER_ENGINE=1
export NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
export N_SAMPLES="${N_SAMPLES:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-16384}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"

export RUN_EVAL=1
export EVAL_INTERVAL="${EVAL_INTERVAL:-20}"
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-32}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"

export SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
export RETAIN_BEST_AND_LAST=1
export RETENTION_METRIC="${RETENTION_METRIC:-eval/aime}"
export RETENTION_POLL_SECONDS="${RETENTION_POLL_SECONDS:-120}"

export SEED="${SEED:-1234}"
export ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
export ROLLOUT_MEM_FRACTION=0.30
export OPD_TEACHER_GPU_SLOT=2
export OPD_TEACHER_TP=1
export OPD_TEACHER_MEM_FRACTION=0.25
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=900
export OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/deepseek-r1-7b-teacher-${SLURM_JOB_ID:-manual}.log}"

exec bash "$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
