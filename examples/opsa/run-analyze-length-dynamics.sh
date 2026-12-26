#!/usr/bin/env bash
set -euo pipefail

# Text analysis of how answers change across checkpoints of one run
# (Bernoulli, seed 5678: base, step 39, step 199). Read-only, no GPU use;
# it runs on a compute node because the dumps need the research environment.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
PROBE="${PROBE:-$OPSA_ROOT/results/opd-fixed-probe-s5678}"
OUTPUT_JSON="${OUTPUT_JSON:-$SLIME_DIR/proposal/opd-length-dynamics/bernoulli_s5678_text_analysis.json}"

export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

cd "$SLIME_DIR"
python scripts/analyze_length_dynamics.py \
  --stage "step0=$PROBE/generated_base/rollout_data/eval_0.pt" \
  --stage "step39=$PROBE/generated_step39/rollout_data/eval_0.pt" \
  --stage "step199=$PROBE/generated_step199/rollout_data/eval_0.pt" \
  --tokenizer "$OPSA_ROOT/models/Qwen3-1.7B" \
  --max-response-len "${MAX_RESPONSE_LEN:-32768}" \
  --output-json "$OUTPUT_JSON"
echo "LENGTH DYNAMICS ANALYSIS DONE"
