#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness}"
export SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$SLIME_DIR"
python3 -m py_compile scripts/analyze_rollout_policy_closeness.py
python3 scripts/analyze_rollout_policy_closeness.py \
  --source "vanilla:$SOURCE_ROOT/vanilla/rollout_data/eval_0.pt" \
  --source "bernoulli:$SOURCE_ROOT/bernoulli/rollout_data/eval_0.pt" \
  --score "vanilla:base:$RESULT_DIR/scores/vanilla_base.pt" \
  --score "vanilla:teacher:$RESULT_DIR/scores/vanilla_teacher.pt" \
  --score "vanilla:vanilla:$RESULT_DIR/scores/vanilla_vanilla.pt" \
  --score "bernoulli:base:$RESULT_DIR/scores/bernoulli_base.pt" \
  --score "bernoulli:teacher:$RESULT_DIR/scores/bernoulli_teacher.pt" \
  --score "bernoulli:bernoulli:$RESULT_DIR/scores/bernoulli_bernoulli.pt" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --fixed-analysis-json "$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed/analysis/metrics.json" \
  --output-dir "$RESULT_DIR/analysis" \
  --skip-plots

echo "ROLLOUT CLOSENESS ANALYSIS COMPLETE: $RESULT_DIR/analysis"
