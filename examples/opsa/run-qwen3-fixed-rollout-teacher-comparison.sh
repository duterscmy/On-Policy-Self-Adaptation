#!/usr/bin/env bash
set -euo pipefail

# Score the exact fixed Qwen3-1.7B AIME24 rollouts previously used for the
# probability probe with the formal 4B-Instruct-2507 and Qwen3-8B teachers.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/opd_logprob_probe}"
export SOURCE_RUN="${SOURCE_RUN:-$PROBE_DIR/runs/aime_qwen3_1p7b_vs_4b}"
export OUTPUT_DIR="${OUTPUT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-fixed-rollout-4b-vs-8b}"
export STUDENT_TOKENIZER="${STUDENT_TOKENIZER:-$OPSA_ROOT/models/Qwen3-1.7B}"
export TEACHER_4B="${TEACHER_4B:-$OPSA_ROOT/models/Qwen3-4B-Instruct-2507}"
export TEACHER_8B="${TEACHER_8B:-$OPSA_ROOT/models/Qwen3-8B}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PROBE_DIR/src:$SLIME_DIR:${PYTHONPATH:-}"

for path in "$SOURCE_RUN" "$STUDENT_TOKENIZER" "$TEACHER_4B" "$TEACHER_8B"; do
  [[ -e "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done

cd "$SLIME_DIR"
python3 -m py_compile \
  scripts/score_fixed_qwen_rollouts_with_teachers.py \
  scripts/analyze_fixed_qwen_teacher_comparison.py

python3 scripts/score_fixed_qwen_rollouts_with_teachers.py \
  --source-run "$SOURCE_RUN" \
  --student-tokenizer "$STUDENT_TOKENIZER" \
  --teacher-4b "$TEACHER_4B" \
  --teacher-8b "$TEACHER_8B" \
  --output-dir "$OUTPUT_DIR"

python3 scripts/analyze_fixed_qwen_teacher_comparison.py \
  --input "$OUTPUT_DIR/token_level_teacher_comparison.parquet" \
  --output-dir "$OUTPUT_DIR/analysis"

echo "QWEN TEACHER COMPARISON COMPLETE: $OUTPUT_DIR"
