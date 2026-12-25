#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-8b-dapo-step39-truncation-analysis.sh"
ROOT="$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-dapo-step39-truncation-analysis"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"

for method in vanilla geometry bernoulli; do
  checkpoint_root="$ROOT/checkpoints/$method"
  result_dir="$ROOT/$method"
  [[ -d "$checkpoint_root/iter_0000039" ]] || {
    echo "ERROR: missing step 39 snapshot for $method" >&2
    exit 1
  }
  mkdir -p "$result_dir"
  job_id="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
    --job-name="q8d-trunc-${method}" \
    --output="$OPSA_ROOT/logs/q8d-trunc-${method}-%j.log" \
    --export="ALL,METHOD=$method,CHECKPOINT_ROOT=$checkpoint_root,RESULT_DIR=$result_dir" \
    "$RUNNER")"
  printf '%s job=%s result=%s\n' "$method" "$job_id" "$result_dir"
done
