#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-8b-dapo-opd-continue-to120.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-06:00:00}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_method() {
  local method="$1"
  local previous_job="$2"
  local history_log="$OPSA_ROOT/logs/qwen3-1.7b-qwen3-8b-dapo-opd-${method}-60-s1234-avg8-through79-combined-${previous_job}.log"
  [[ -f "$history_log" ]] || { echo "ERROR: missing $history_log" >&2; exit 1; }
  local job_id
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8d-${method}-to119" \
    --output="$OPSA_ROOT/logs/study-q8d-${method}-to119-%j.log" \
    --export="ALL,METHOD_SHORT=$method,TARGET_NUM_ROLLOUT=120,RESUME_STEP=79,RETAIN_EXTRA_STEPS=79,HISTORY_LOG=$history_log" \
    "$RUNNER")"
  printf '%s resume_step=79 target_step=119 protected_step=79 job=%s\n' "$method" "$job_id"
}

submit_method geometry 3543327
submit_method bernoulli 3543328
