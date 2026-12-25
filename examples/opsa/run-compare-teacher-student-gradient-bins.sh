#!/usr/bin/env bash
set -euo pipefail

# Re-aggregate previously scored Qwen and DeepSeek/JustRL rollouts.  No model
# inference is performed, but this must run on a compute node because it loads
# the OPSA aarch64 PyTorch environment and Slime Sample objects.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 scripts/compare_teacher_student_gradient_bins.py \
  --qwen-parquet "$OPSA_ROOT/opd_logprob_probe/runs/aime_qwen3_1p7b_vs_4b/analysis/token_level_all.parquet" \
  --deepseek-probe "$OPSA_ROOT/results/deepseek-r1-distill-justrl-base-probe-s1234/generated_base/rollout_data/eval_0.pt" \
  --output-dir "$OPSA_ROOT/results/teacher-student-gradient-bin-comparison"
