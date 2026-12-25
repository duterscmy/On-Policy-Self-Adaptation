#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-all-method-policy-closeness}"
SCORER="$SLIME_DIR/examples/opsa/run-qwen3-4b-all-method-policy-closeness-score.sh"
ANALYZER="$SLIME_DIR/examples/opsa/run-qwen3-4b-all-method-policy-closeness-analysis.sh"
ARRAY_SPEC="${ARRAY_SPEC:-0-7}"

mkdir -p "$OPSA_ROOT/logs" "$RESULT_DIR/scores_fixed" "$RESULT_DIR/scores_on_policy"

score_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=03:00:00 \
  --array="${ARRAY_SPEC}%4" \
  --job-name=q4b-all-close \
  --output="$OPSA_ROOT/logs/q4b-all-close-%A_%a.out" \
  --export="ALL,RESULT_DIR=$RESULT_DIR" \
  "$SCORER")"

analysis_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=01:00:00 \
  --dependency="afterok:$score_job" \
  --job-name=q4b-all-close-sum \
  --output="$OPSA_ROOT/logs/q4b-all-close-sum-%j.out" \
  --export="ALL,RESULT_DIR=$RESULT_DIR" \
  "$ANALYZER")"

printf 'score-array: %s tasks=%s (fixed Base prefixes for all; extra on-policy GC/SuRe/Power)\n' "$score_job" "$ARRAY_SPEC"
printf 'analysis:    %s (afterok:%s; fixed-state and on-policy outputs)\n' "$analysis_job" "$score_job"
printf 'result-dir:  %s\n' "$RESULT_DIR"
