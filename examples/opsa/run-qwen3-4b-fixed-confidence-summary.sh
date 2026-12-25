#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="$OPSA_ROOT/slime-upstream"
SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed}"
ANALYSIS_DIR="$RESULT_DIR/analysis_all_methods"

export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
mkdir -p "$ANALYSIS_DIR"
cd "$SLIME_DIR"

python3 -m py_compile scripts/analyze_fixed_state_confidence_distributions.py
python3 scripts/analyze_fixed_state_confidence_distributions.py \
  --source "$SOURCE_DUMP" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$ANALYSIS_DIR" \
  --model "vanilla:Vanilla OPD (step 119):step119:$RESULT_DIR/fixed_base_scored_by_vanilla_step119.pt" \
  --model "geometry:Geometry-corrected OPD (step 39):geometry:$RESULT_DIR/fixed_base_scored_by_geometry_step39.pt" \
  --model "bernoulli:Bernoulli OPD (step 39):step39:$RESULT_DIR/fixed_base_scored_by_bernoulli_step39.pt" \
  --model "sure:SuRe (step 139):sure:$RESULT_DIR/fixed_base_scored_by_sure_step139.pt" \
  --model "power:PowerOPD alpha=5 update-matched (step 119):power_update_matched:$RESULT_DIR/fixed_base_scored_by_power_a5_update_matched_step119.pt"

gnuplot -e "confidence_csv='$ANALYSIS_DIR/fixed_confidence_bins.csv'; updates_csv='$ANALYSIS_DIR/fixed_base_bin_updates.csv'; out_dir='$ANALYSIS_DIR'" \
  scripts/plot_fixed_state_confidence_distributions.gp

echo "FIXED-STATE ALL-METHOD ANALYSIS COMPLETE: $ANALYSIS_DIR"
