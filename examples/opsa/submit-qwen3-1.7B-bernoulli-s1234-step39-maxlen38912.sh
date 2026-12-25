#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-bernoulli-s1234-step39-maxlen38912.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

[[ -x "$RUNNER" ]] || { echo "ERROR: script is not executable: $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

submit_eval() {
  local suite="$1"
  local repeats="$2"
  local job_id
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:2 --time="$TIME_LIMIT" \
    --job-name="bern39-${suite}-r38912" \
    --output="$OPSA_ROOT/logs/bernoulli-s1234-step39-${suite}-maxlen38912-%j.log" \
    --export="ALL,EVAL_SUITE=$suite,N_SAMPLES_PER_EVAL_PROMPT=$repeats" \
    "$RUNNER")"
  printf '%s\trepeats=%s\tjob=%s\n' "$suite" "$repeats" "$job_id"
}

submit_eval aime24 32
submit_eval aime25 32
submit_eval hmmt25 32
submit_eval amc23 32
submit_eval math500 4

