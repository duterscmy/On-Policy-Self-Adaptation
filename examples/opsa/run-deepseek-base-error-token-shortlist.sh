#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SOURCE="${SOURCE:-$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234/generated_base/rollout_data/eval_0.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234/case_shortlist}"
TOKENIZER="${TOKENIZER:-$OPSA_ROOT/outputs/deepseek-r1-distill-qwen1p5b-to-deepseek-r1-distill-qwen7b-poweropd-a5-paper-recipe-1500-s1234/model_only_hf/step_0001499}"

export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$SLIME_DIR"
python3 -m py_compile scripts/shortlist_deepseek_base_error_tokens.py
python3 scripts/shortlist_deepseek_base_error_tokens.py \
  --source "$SOURCE" \
  --tokenizer "$TOKENIZER" \
  --output-dir "$OUTPUT_DIR"
