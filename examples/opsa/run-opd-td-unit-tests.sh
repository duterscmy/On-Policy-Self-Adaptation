#!/usr/bin/env bash
set -euo pipefail

# Trajectory Dropout tests: CPU mask/span checks plus GPU FlexAttention checks
# against dense attention and Transformer Engine THD flash attention.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"
export CUDA_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
NCCL_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1
GCC14_LIB=/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64
TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cd "$SLIME_DIR"
python -m compileall -q \
  slime/backends/megatron_utils/trajectory_dropout.py \
  slime/backends/megatron_utils/opd.py \
  slime/backends/megatron_utils/loss.py \
  slime/backends/megatron_utils/model.py \
  slime/utils/arguments.py
nvidia-smi -L
pytest -q -rs tests/test_trajectory_dropout.py tests/test_opd_objectives.py
