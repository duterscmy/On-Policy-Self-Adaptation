#!/usr/bin/env bash
set -euo pipefail

# Continue the matched Qwen3-1.7B -> Qwen3-8B-DAPO runs from step 59:
# Vanilla receives 60 additional updates; Geometry and Bernoulli receive 20.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-8b-dapo-opd-continue-to120.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_continuation() {
  local method="$1"
  local target_num_rollout="$2"
  local time_limit="$3"
  local target_last_step="$((target_num_rollout - 1))"
  local job_id

  job_id="$(
    sbatch --parsable \
      -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$time_limit" \
      --job-name="q8d-${method}-to${target_last_step}" \
      --output="$OPSA_ROOT/logs/study-q8d-${method}-to${target_last_step}-%j.log" \
      --export="ALL,METHOD_SHORT=$method,TARGET_NUM_ROLLOUT=$target_num_rollout" \
      "$RUNNER"
  )"
  printf '%s target_step=%s job=%s\n' "$method" "$target_last_step" "$job_id"
}

submit_continuation vanilla 120 08:00:00
submit_continuation geometry 80 04:00:00
submit_continuation bernoulli 80 04:00:00
