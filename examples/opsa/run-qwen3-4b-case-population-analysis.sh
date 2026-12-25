#!/usr/bin/env bash
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
SOURCE_ROOT="$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768"
RESULT_DIR="$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-case-analysis"
OLD_SCORES="$OPSA_ROOT/results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness/scores"
export PYTHONPATH="$SLIME_DIR:${PYTHONPATH:-}"
cd "$SLIME_DIR"
python3 scripts/analyze_bernoulli_case_population.py \
  --source "$SOURCE_ROOT/bernoulli/rollout_data/eval_0.pt" \
  --candidates "$RESULT_DIR/candidate_pairs.json" \
  --score "base:$OLD_SCORES/bernoulli_base.pt" \
  --score "teacher:$OLD_SCORES/bernoulli_teacher.pt" \
  --score "vanilla:$RESULT_DIR/scores/bernoulli_rollouts_vanilla.pt" \
  --score "bernoulli:$OLD_SCORES/bernoulli_bernoulli.pt" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$RESULT_DIR/population"
