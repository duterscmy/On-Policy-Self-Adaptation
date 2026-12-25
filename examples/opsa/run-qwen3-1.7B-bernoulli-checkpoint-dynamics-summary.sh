#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234}"
ANALYSIS_DIR="$PROBE_DIR/analysis"

python3 "$SLIME_DIR/scripts/analyze_opd_checkpoint_dynamics.py" \
  --checkpoint "0:base:$PROBE_DIR/generated_base/rollout_data/eval_0.pt" \
  --checkpoint "19:step19:$PROBE_DIR/generated_step19/rollout_data/eval_0.pt" \
  --checkpoint "39:step39:$PROBE_DIR/generated_step39/rollout_data/eval_0.pt" \
  --checkpoint "79:step79:$PROBE_DIR/generated_step79/rollout_data/eval_0.pt" \
  --checkpoint "119:step119:$PROBE_DIR/generated_step119/rollout_data/eval_0.pt" \
  --output-dir "$ANALYSIS_DIR"

echo "CHECKPOINT DYNAMICS ANALYSIS FINISHED: $ANALYSIS_DIR"
