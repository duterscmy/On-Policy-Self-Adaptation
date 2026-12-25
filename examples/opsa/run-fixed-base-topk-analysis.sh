#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

Q8D_RESULT_DIR="${Q8D_RESULT_DIR:-$OPSA_ROOT/results/fixed-base-topk-qwen1.7b-to-qwen3-8b-dapo}"
DEEPSEEK_RESULT_DIR="${DEEPSEEK_RESULT_DIR:-$OPSA_ROOT/results/fixed-base-topk-deepseek1.5b-to-deepseek7b}"

cd "$SLIME_DIR"
python3 -m py_compile scripts/analyze_fixed_rollout_topk.py

python3 scripts/analyze_fixed_rollout_topk.py \
  --setting qwen3-1.7b-to-qwen3-8b-dapo-rl \
  --source-dump "$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt" \
  --score-dir "$Q8D_RESULT_DIR/scores" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --k 1 5 10 20 \
  --output "$Q8D_RESULT_DIR/topk_overlap_base.csv"

python3 scripts/analyze_fixed_rollout_topk.py \
  --setting deepseek-r1-distill-qwen-1.5b-to-7b \
  --source-dump "$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234/generated_base/rollout_data/eval_0.pt" \
  --score-dir "$DEEPSEEK_RESULT_DIR/scores" \
  --tokenizer "$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B" \
  --k 1 5 10 20 \
  --output "$DEEPSEEK_RESULT_DIR/topk_overlap_base.csv"

echo "FIXED-BASE TOP-K ANALYSIS COMPLETE"
echo "$Q8D_RESULT_DIR/topk_overlap_base.csv"
echo "$DEEPSEEK_RESULT_DIR/topk_overlap_base.csv"
