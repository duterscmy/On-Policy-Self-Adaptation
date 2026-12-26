#!/usr/bin/env bash
set -euo pipefail

# Rebuild the Megatron torch_dist checkpoint of the initial Qwen3-1.7B student
# from the local Hugging Face checkpoint. Run only on a GH200 compute node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/Qwen3-1.7B}"
export STUDENT_MCORE="${STUDENT_MCORE:-${STUDENT_HF}_torch_dist}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:${PYTHONPATH:-}"

[[ -f "$STUDENT_HF/config.json" ]] || { echo "ERROR: missing student $STUDENT_HF" >&2; exit 1; }
echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"

if [[ -f "$STUDENT_MCORE/latest_checkpointed_iteration.txt" && -d "$STUDENT_MCORE/release" ]]; then
  echo "Conversion already complete: $STUDENT_MCORE"
else
  [[ ! -e "$STUDENT_MCORE" ]] || { echo "ERROR: refusing to overwrite incomplete $STUDENT_MCORE" >&2; exit 1; }
  stage_path="${STUDENT_MCORE}.incomplete-${SLURM_JOB_ID:-manual}"
  [[ ! -e "$stage_path" ]] || { echo "ERROR: stale staging path $stage_path" >&2; exit 1; }
  cd "$SLIME_DIR"
  source scripts/models/qwen3-1.7B.sh
  python3 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$STUDENT_HF" \
    --save "$stage_path"
  [[ -f "$stage_path/latest_checkpointed_iteration.txt" && -d "$stage_path/release" ]] || {
    echo "ERROR: conversion incomplete: $stage_path" >&2
    exit 1
  }
  mv "$stage_path" "$STUDENT_MCORE"
fi

echo "QWEN3-1.7B TORCH_DIST PREPARATION COMPLETE: $STUDENT_MCORE"
