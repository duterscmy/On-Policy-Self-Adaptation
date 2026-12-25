#!/usr/bin/env bash
set -euo pipefail

# Convert the local Qwen3-8B Hugging Face checkpoint to the torch_dist format
# required by Slime's actor. This runs on a GH200 compute node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export HF_CKPT="${HF_CKPT:-$OPSA_ROOT/models/Qwen3-8B}"
export MCORE_CKPT="${MCORE_CKPT:-$OPSA_ROOT/models/Qwen3-8B_torch_dist}"
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-$SLIME_DIR/scripts/models/qwen3-8B.sh}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

[[ -f "$HF_CKPT/config.json" ]] || { echo "ERROR: missing $HF_CKPT/config.json" >&2; exit 1; }
[[ -f "$MODEL_ARGS_SCRIPT" ]] || { echo "ERROR: missing $MODEL_ARGS_SCRIPT" >&2; exit 1; }

if [[ -f "$MCORE_CKPT/latest_checkpointed_iteration.txt" && -d "$MCORE_CKPT/release" ]]; then
  echo "Conversion already complete: $MCORE_CKPT"
  exit 0
fi

[[ ! -e "$MCORE_CKPT" ]] || { echo "ERROR: refusing to overwrite incomplete $MCORE_CKPT" >&2; exit 1; }
stage_path="${MCORE_CKPT}.incomplete-${SLURM_JOB_ID:-manual}"
[[ ! -e "$stage_path" ]] || { echo "ERROR: stale staging path $stage_path" >&2; exit 1; }

cd "$SLIME_DIR"
source "$MODEL_ARGS_SCRIPT"
python3 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$HF_CKPT" \
  --save "$stage_path"

[[ -f "$stage_path/latest_checkpointed_iteration.txt" && -d "$stage_path/release" ]] || {
  echo "ERROR: conversion incomplete: $stage_path" >&2
  exit 1
}
mv "$stage_path" "$MCORE_CKPT"
echo "QWEN3 CONVERSION COMPLETE: $MCORE_CKPT"
