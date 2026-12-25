#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-all-method-policy-closeness}"
export SOURCE_ROOT="${SOURCE_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
export FIXED_SOURCE="${FIXED_SOURCE:-$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt}"
export OLD_RESULT="$OPSA_ROOT/results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness"
export TOKENIZER="$OPSA_ROOT/models/Qwen3-1.7B"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python3 -m py_compile scripts/analyze_rollout_policy_closeness.py

common_sources=(
  --source "vanilla:$SOURCE_ROOT/vanilla/rollout_data/eval_0.pt"
  --source "geometry:$SOURCE_ROOT/geometry/rollout_data/eval_0.pt"
  --source "bernoulli:$SOURCE_ROOT/bernoulli/rollout_data/eval_0.pt"
  --source "sure:$SOURCE_ROOT/sure/rollout_data/eval_0.pt"
  --source "power:$SOURCE_ROOT/power_update_matched/rollout_data/eval_0.pt"
)
on_policy_scores=(
  --score "vanilla:base:$OLD_RESULT/scores/vanilla_base.pt"
  --score "vanilla:teacher:$OLD_RESULT/scores/vanilla_teacher.pt"
  --score "vanilla:vanilla:$OLD_RESULT/scores/vanilla_vanilla.pt"
  --score "bernoulli:base:$OLD_RESULT/scores/bernoulli_base.pt"
  --score "bernoulli:teacher:$OLD_RESULT/scores/bernoulli_teacher.pt"
  --score "bernoulli:bernoulli:$OLD_RESULT/scores/bernoulli_bernoulli.pt"
  --score "geometry:base:$RESULT_DIR/scores_on_policy/geometry_base.pt"
  --score "geometry:teacher:$RESULT_DIR/scores_on_policy/geometry_teacher.pt"
  --score "geometry:geometry:$RESULT_DIR/scores_on_policy/geometry_geometry.pt"
  --score "sure:base:$RESULT_DIR/scores_on_policy/sure_base.pt"
  --score "sure:teacher:$RESULT_DIR/scores_on_policy/sure_teacher.pt"
  --score "sure:sure:$RESULT_DIR/scores_on_policy/sure_sure.pt"
  --score "power:base:$RESULT_DIR/scores_on_policy/power_update_matched_base.pt"
  --score "power:teacher:$RESULT_DIR/scores_on_policy/power_update_matched_teacher.pt"
  --score "power:power:$RESULT_DIR/scores_on_policy/power_update_matched_power.pt"
)

python3 scripts/analyze_rollout_policy_closeness.py \
  "${common_sources[@]}" \
  "${on_policy_scores[@]}" \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RESULT_DIR/analysis_on_policy" \
  --skip-plots

python3 scripts/analyze_rollout_policy_closeness.py \
  --source "vanilla:$FIXED_SOURCE" \
  --source "geometry:$FIXED_SOURCE" \
  --source "bernoulli:$FIXED_SOURCE" \
  --source "sure:$FIXED_SOURCE" \
  --source "power:$FIXED_SOURCE" \
  --source "power_reference:$FIXED_SOURCE" \
  --score "vanilla:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "vanilla:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "vanilla:vanilla:$RESULT_DIR/scores_fixed/vanilla.pt" \
  --score "geometry:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "geometry:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "geometry:geometry:$RESULT_DIR/scores_fixed/geometry.pt" \
  --score "bernoulli:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "bernoulli:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "bernoulli:bernoulli:$RESULT_DIR/scores_fixed/bernoulli.pt" \
  --score "sure:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "sure:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "sure:sure:$RESULT_DIR/scores_fixed/sure.pt" \
  --score "power:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "power:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "power:power:$RESULT_DIR/scores_fixed/power.pt" \
  --score "power_reference:base:$RESULT_DIR/scores_fixed/base.pt" \
  --score "power_reference:teacher:$RESULT_DIR/scores_fixed/teacher.pt" \
  --score "power_reference:power_reference:$RESULT_DIR/scores_fixed/power_reference.pt" \
  --tokenizer "$TOKENIZER" \
  --output-dir "$RESULT_DIR/analysis_fixed_base" \
  --skip-plots

gnuplot -e "data_dir='$RESULT_DIR/analysis_on_policy'; out_dir='$RESULT_DIR/analysis_on_policy'; show_reference=0" \
  scripts/plot_all_method_policy_closeness.gp
gnuplot -e "data_dir='$RESULT_DIR/analysis_fixed_base'; out_dir='$RESULT_DIR/analysis_fixed_base'; show_reference=1" \
  scripts/plot_all_method_policy_closeness.gp

echo "ALL-METHOD POLICY CLOSENESS ANALYSIS COMPLETE: $RESULT_DIR"
