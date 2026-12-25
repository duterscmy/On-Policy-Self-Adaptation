#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-R1-Distill 1.5B/7B wrapper for the shared fixed-trajectory probe.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export HF_CKPT="${HF_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export MCORE_CKPT="${MCORE_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B_torch_dist}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B}"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/deepseek-r1-distill-qwen-1.5B.sh}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OPSA_ROOT/outputs/deepseek-r1-distill-opd-vanilla-200-s1234}"
export PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234}"

export DISABLE_THINKING="${DISABLE_THINKING:-0}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.30}"
export OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.25}"
export OPD_TEACHER_CHUNKED_PREFILL_SIZE="${OPD_TEACHER_CHUNKED_PREFILL_SIZE:-2048}"
export OPD_TEACHER_DISABLE_CUDA_GRAPH="${OPD_TEACHER_DISABLE_CUDA_GRAPH:-1}"
export OPD_FIXED_PROBE_CONCURRENCY="${OPD_FIXED_PROBE_CONCURRENCY:-2}"
export SEED="${SEED:-1234}"
export ROLLOUT_SEED="${ROLLOUT_SEED:-42}"

exec bash "$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-fixed-probe.sh"
