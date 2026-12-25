#!/usr/bin/env bash
set -euo pipefail
OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
bash "$SLIME_DIR/examples/opsa/run-qwen3-4b-case-selected-analysis.sh"
bash "$SLIME_DIR/examples/opsa/run-qwen3-4b-case-population-analysis.sh"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
cd "$SLIME_DIR"
python3 scripts/build_bernoulli_case_report.py \
  --result-dir "$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis" \
  --confidence-summary "$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/analysis/model_summary.csv" \
  --fixed-bins "$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed/analysis/binned_metrics.csv"
