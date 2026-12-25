#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
INPUT="${INPUT:-$OPSA_ROOT/results/qwen3-1.7b-fixed-rollout-4b-vs-8b/token_level_teacher_comparison.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-fixed-rollout-4b-vs-8b/analysis/average-gradient-by-probability}"

cd "$SLIME_DIR"
python3 scripts/plot_average_gradient_by_probability.py \
  --input "$INPUT" \
  --output-dir "$OUTPUT_DIR" \
  --teacher-prefix teacher4b \
  --sure-alpha 1.0 \
  --balance-alpha 0.5 \
  --balance-bins 10 \
  --balance-max-weight 5.0

gnuplot -e "input='$OUTPUT_DIR/average_gradient_by_probability.csv'; outdir='$OUTPUT_DIR'" \
  scripts/plot_average_gradient_by_probability.gp

echo "AVERAGE GRADIENT PLOTS COMPLETE: $OUTPUT_DIR"
