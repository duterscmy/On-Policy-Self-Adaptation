#!/usr/bin/env bash
set -euo pipefail

# Reuse the already-generated base Qwen3-1.7B AIME24 rollouts.  Each best
# checkpoint scores identical token IDs; the tiny one-token eval only starts
# the standard Slime endpoint and is not part of the mechanism analysis.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-fixed-probe.sh"
SOURCE_DUMP="${SOURCE_DUMP:-$OPSA_ROOT/results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed}"
VANILLA_ROOT="${VANILLA_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-vanilla-all-700-4b}"
BERNOULLI_ROOT="${BERNOULLI_ROOT:-$OPSA_ROOT/outputs/qwen3-1.7b-opd-bernoulli-all-700-4b}"

for path in "$RUNNER" "$SOURCE_DUMP" "$VANILLA_ROOT/iter_0000119" "$BERNOULLI_ROOT/iter_0000039"; do
  [[ -e "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done
mkdir -p "$OUTPUT_DIR" "$OPSA_ROOT/logs"

CHECKPOINT_ROOT="$VANILLA_ROOT" \
PROBE_TARGET=step119 \
PROBE_DIR="$OUTPUT_DIR/runtime_vanilla" \
N_SAMPLES_PER_EVAL_PROMPT=1 \
EVAL_MAX_RESPONSE_LEN=1 \
OPD_FIXED_PROBE_SOURCE_DUMP="$SOURCE_DUMP" \
OPD_FIXED_PROBE_SCORE_OUTPUT="$OUTPUT_DIR/fixed_base_scored_by_vanilla_step119.pt" \
OPD_FIXED_PROBE_RESCORE_TEACHER=0 \
LOG_FILE="$OPSA_ROOT/logs/fixed-best-vs-b-best-vanilla-${SLURM_JOB_ID:-manual}.log" \
bash "$RUNNER"

CHECKPOINT_ROOT="$BERNOULLI_ROOT" \
PROBE_TARGET=step39 \
PROBE_DIR="$OUTPUT_DIR/runtime_bernoulli" \
N_SAMPLES_PER_EVAL_PROMPT=1 \
EVAL_MAX_RESPONSE_LEN=1 \
OPD_FIXED_PROBE_SOURCE_DUMP="$SOURCE_DUMP" \
OPD_FIXED_PROBE_SCORE_OUTPUT="$OUTPUT_DIR/fixed_base_scored_by_bernoulli_step39.pt" \
OPD_FIXED_PROBE_RESCORE_TEACHER=0 \
LOG_FILE="$OPSA_ROOT/logs/fixed-best-vs-b-best-bernoulli-${SLURM_JOB_ID:-manual}.log" \
bash "$RUNNER"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH="$OPSA_ROOT/Megatron-LM:$SLIME_DIR:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"
cd "$SLIME_DIR"
python3 scripts/analyze_vanilla_bernoulli_fixed_rollouts.py \
  --source "$SOURCE_DUMP" \
  --vanilla "$OUTPUT_DIR/fixed_base_scored_by_vanilla_step119.pt" \
  --bernoulli "$OUTPUT_DIR/fixed_base_scored_by_bernoulli_step39.pt" \
  --hf-checkpoint "$OPSA_ROOT/models/Qwen3-1.7B" \
  --output-dir "$OUTPUT_DIR/analysis"

echo "ANALYSIS COMPLETE: $OUTPUT_DIR/analysis"
