#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-4b-confidence-distribution-eval.sh"
SUMMARY_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-4b-confidence-distribution-summary.sh"

mkdir -p "$OPSA_ROOT/logs" "$RESULT_ROOT"

eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --array='0-4%2' \
  --job-name=conf-dist-4b \
  --output="$OPSA_ROOT/logs/conf-dist-4b-%A_%a.log" \
  --export="ALL,RESULT_ROOT=$RESULT_ROOT" \
  "$EVAL_RUNNER")"

summary_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --dependency="afterok:$eval_job" \
  --job-name=conf-dist-sum \
  --output="$OPSA_ROOT/logs/conf-dist-summary-%j.log" \
  --export="ALL,RESULT_ROOT=$RESULT_ROOT" \
  "$SUMMARY_RUNNER")"

printf 'eval-array=%s (base, vanilla119, geometry39, bernoulli39, sure139)\n' "$eval_job"
printf 'summary=%s dependency=afterok:%s\n' "$summary_job" "$eval_job"
printf 'result-root=%s\n' "$RESULT_ROOT"
