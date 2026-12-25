#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-4b-vanilla-vs-bernoulli-rollout-closeness}"
SCORER="$SLIME_DIR/examples/opsa/run-qwen3-4b-vanilla-bernoulli-rollout-closeness-score.sh"
ANALYZER="$SLIME_DIR/examples/opsa/run-qwen3-4b-vanilla-bernoulli-rollout-closeness-analysis.sh"

mkdir -p "$OPSA_ROOT/logs" "$RESULT_DIR/scores"

score_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=06:00:00 \
  --array='0-3' \
  --job-name=q4b-vb-close \
  --output="$OPSA_ROOT/logs/q4b-vb-close-%A_%a.out" \
  --export="ALL,RESULT_DIR=$RESULT_DIR" \
  "$SCORER")"

analysis_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=01:00:00 \
  --dependency="afterok:$score_job" \
  --job-name=q4b-vb-analyze \
  --output="$OPSA_ROOT/logs/q4b-vb-analyze-%j.out" \
  --export="ALL,RESULT_DIR=$RESULT_DIR" \
  "$ANALYZER")"

printf 'score-array: %s (base, teacher4B, vanilla119, bernoulli39)\n' "$score_job"
printf 'analysis:    %s (afterok:%s)\n' "$analysis_job" "$score_job"
printf 'result-dir:  %s\n' "$RESULT_DIR"
