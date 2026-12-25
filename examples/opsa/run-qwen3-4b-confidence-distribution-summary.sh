#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
ANALYSIS_DIR="$RESULT_ROOT/analysis"

export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
mkdir -p "$ANALYSIS_DIR"
cd "$SLIME_DIR"

python3 scripts/analyze_decode_confidence_distributions.py \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$ANALYSIS_DIR" \
  --model "base:Base:$RESULT_ROOT/base/rollout_data/eval_0.pt" \
  --model "vanilla:Vanilla OPD (step 119):$RESULT_ROOT/vanilla/rollout_data/eval_0.pt" \
  --model "geometry:Geometry-corrected OPD (step 39):$RESULT_ROOT/geometry/rollout_data/eval_0.pt" \
  --model "bernoulli:Bernoulli OPD (step 39):$RESULT_ROOT/bernoulli/rollout_data/eval_0.pt" \
  --model "sure:SuRe (step 139):$RESULT_ROOT/sure/rollout_data/eval_0.pt" \
  --model "power:PowerOPD alpha=5 update-matched (step 119):$RESULT_ROOT/power_update_matched/rollout_data/eval_0.pt"

gnuplot -e "bins='$ANALYSIS_DIR/confidence_bins.csv'; outdir='$ANALYSIS_DIR'" \
  scripts/plot_decode_confidence_distributions.gp

gnuplot -e "datafile='$ANALYSIS_DIR/confidence_bins.csv'; out_dir='$ANALYSIS_DIR'" \
  scripts/plot_confidence_distribution_clean.gp

echo "CONFIDENCE DISTRIBUTION ANALYSIS COMPLETE: $ANALYSIS_DIR"
