#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
CAL_DATASET="${CAL_DATASET:-math500}"
CAL_SAMPLES="${CAL_SAMPLES:-8}"
EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
ARRAY_SPEC="${ARRAY_SPEC:-0-7}"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/qwen3-1.7b-4b-best-answer-calibration-${CAL_DATASET}-k${CAL_SAMPLES}-l${EVAL_MAX_RESPONSE_LEN}}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-4b-answer-calibration-eval.sh"
SUMMARY_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-4b-answer-calibration-summary.sh"

for script in "$EVAL_RUNNER" "$SUMMARY_RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs" "$RESULT_ROOT"

exports="ALL,RESULT_ROOT=$RESULT_ROOT,CAL_DATASET=$CAL_DATASET,CAL_SAMPLES=$CAL_SAMPLES,EVAL_MAX_RESPONSE_LEN=$EVAL_MAX_RESPONSE_LEN"
eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time="$TIME_LIMIT" \
  --array="${ARRAY_SPEC}%${MAX_CONCURRENT}" \
  --job-name=answer-cal-eval \
  --output="$OPSA_ROOT/logs/answer-cal-eval-%A_%a.log" \
  --export="$exports" \
  "$EVAL_RUNNER")"

summary_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=00:30:00 \
  --dependency="afterok:$eval_job" \
  --job-name=answer-cal-sum \
  --output="$OPSA_ROOT/logs/answer-cal-summary-%j.log" \
  --export="$exports" \
  "$SUMMARY_RUNNER")"

printf 'eval-array=%s tasks=%s (0 base, 1 vanilla119, 2 geometry39, 3 bernoulli39, 4 sure139, 5 power119, 6 balanced39, 7 power-reference1499)\n' "$eval_job" "$ARRAY_SPEC"
printf 'summary=%s dependency=afterok:%s\n' "$summary_job" "$eval_job"
printf 'dataset=%s samples-per-prompt=%s result-root=%s\n' "$CAL_DATASET" "$CAL_SAMPLES" "$RESULT_ROOT"
