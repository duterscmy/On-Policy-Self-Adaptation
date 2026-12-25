#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-R1-Distill-Qwen-1.5B wrapper around the shared eval-only runner.
# Expected allocation: 2 actor GPUs + 2 SGLang rollout GPUs on one GH200 node.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export HF_CKPT="${HF_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export MCORE_CKPT="${MCORE_CKPT:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B_torch_dist}"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-scripts/models/deepseek-r1-distill-qwen-1.5B.sh}"
export DISABLE_THINKING="${DISABLE_THINKING:-0}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"

exec bash "$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
