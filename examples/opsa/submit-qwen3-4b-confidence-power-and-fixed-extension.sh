#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="$OPSA_ROOT/slime-upstream"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RESULT_ROOT="$OPSA_ROOT/results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768"
FIXED_RESULT="$OPSA_ROOT/results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed"

FIXED_SCORE="$SLIME_DIR/examples/opsa/run-qwen3-4b-fixed-confidence-additional-score.sh"
FIXED_SUMMARY="$SLIME_DIR/examples/opsa/run-qwen3-4b-fixed-confidence-summary.sh"
ONPOLICY_EVAL="$SLIME_DIR/examples/opsa/run-qwen3-4b-confidence-distribution-eval.sh"
ONPOLICY_SUMMARY="$SLIME_DIR/examples/opsa/run-qwen3-4b-confidence-distribution-summary.sh"

mkdir -p "$OPSA_ROOT/logs" "$RESULT_ROOT/power_update_matched/rollout_data" "$FIXED_RESULT"

fixed_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=02:00:00 \
  --job-name=q4b-fixed-extra \
  --output="$OPSA_ROOT/logs/q4b-fixed-extra-%j.log" \
  "$FIXED_SCORE")"

fixed_summary_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:15:00 \
  --dependency="afterok:$fixed_job" \
  --job-name=q4b-fixed-sum \
  --output="$OPSA_ROOT/logs/q4b-fixed-sum-%j.log" \
  "$FIXED_SUMMARY")"

power_dump="$RESULT_ROOT/power_update_matched/rollout_data/eval_0.pt"
if [[ -f "$power_dump" ]]; then
  onpolicy_dependency=""
  onpolicy_job="already-complete"
else
  onpolicy_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=04:00:00 \
    --array=5 \
    --job-name=conf-power-4b \
    --output="$OPSA_ROOT/logs/conf-power-4b-%A_%a.log" \
    --export="ALL,RESULT_ROOT=$RESULT_ROOT" \
    "$ONPOLICY_EVAL")"
  onpolicy_dependency="--dependency=afterok:$onpolicy_job"
fi

onpolicy_summary_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:15:00 \
  $onpolicy_dependency \
  --job-name=conf-power-sum \
  --output="$OPSA_ROOT/logs/conf-power-summary-%j.log" \
  --export="ALL,RESULT_ROOT=$RESULT_ROOT" \
  "$ONPOLICY_SUMMARY")"

printf 'fixed-score=%s (Geometry39, SuRe139, PowerOPD-matched119; identical Base trajectories)\n' "$fixed_job"
printf 'fixed-summary=%s dependency=afterok:%s\n' "$fixed_summary_job" "$fixed_job"
printf 'on-policy-power=%s (AIME24 k=4, max_len=32768)\n' "$onpolicy_job"
printf 'on-policy-summary=%s\n' "$onpolicy_summary_job"
