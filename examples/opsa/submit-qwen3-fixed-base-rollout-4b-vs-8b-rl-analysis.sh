#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RESULT_DIR="${RESULT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal}"
SCORER="$SLIME_DIR/examples/opsa/run-qwen3-fixed-base-rollout-teacher-score.sh"
ANALYZER="$SLIME_DIR/examples/opsa/run-qwen3-fixed-base-rollout-teacher-analysis.sh"

mkdir -p "$OPSA_ROOT/logs" "$RESULT_DIR"

score4b_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=08:00:00 \
  --job-name=tsig-4b \
  --output="$OPSA_ROOT/logs/teacher-signal-4b-%j.out" \
  --export="ALL,TEACHER_KEY=teacher4b,RESULT_DIR=$RESULT_DIR" \
  "$SCORER")"

score8b_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=08:00:00 \
  --job-name=tsig-8brl \
  --output="$OPSA_ROOT/logs/teacher-signal-8brl-%j.out" \
  --export="ALL,TEACHER_KEY=teacher8b_rl,RESULT_DIR=$RESULT_DIR" \
  "$SCORER")"

analysis_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 --time=00:45:00 \
  --dependency="afterok:$score4b_job:$score8b_job" \
  --job-name=tsig-analysis \
  --output="$OPSA_ROOT/logs/teacher-signal-analysis-%j.out" \
  --export="ALL,RESULT_DIR=$RESULT_DIR" \
  "$ANALYZER")"

printf '4B scorer:   %s\n' "$score4b_job"
printf '8B-RL scorer:%s\n' "$score8b_job"
printf 'analysis:    %s (afterok:%s:%s)\n' "$analysis_job" "$score4b_job" "$score8b_job"
printf 'result dir:  %s\n' "$RESULT_DIR"
