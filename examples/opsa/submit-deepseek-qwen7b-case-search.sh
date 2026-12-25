#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/run-deepseek-qwen7b-case-search.sh"
RESULT_ROOT="${RESULT_ROOT:-$OPSA_ROOT/results/deepseek1p5b-to-qwen7b-vanilla-bernoulli-case-search}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"

[[ -f "$RUNNER" ]] || { echo "ERROR: missing runner: $RUNNER" >&2; exit 1; }
mkdir -p "$RESULT_ROOT" "$OPSA_ROOT/logs"

job_id="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=2 \
  --cpus-per-task=32 \
  --mem=160G \
  --time="$TIME_LIMIT" \
  --array="0-1%$ARRAY_CONCURRENCY" \
  --job-name=ds-case-search \
  --output="$OPSA_ROOT/logs/ds-case-search-%A_%a.log" \
  --export="ALL,RESULT_ROOT=$RESULT_ROOT" \
  --wrap="method=vanilla; if [[ \$SLURM_ARRAY_TASK_ID == 1 ]]; then method=bernoulli; fi; METHOD=\$method bash '$RUNNER'")"

echo "DeepSeek Vanilla/Bernoulli AIME24 case-search array: $job_id"
echo "Results: $RESULT_ROOT"

