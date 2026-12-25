#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
LOG_DIR="$OPSA_ROOT/logs"

PREP_SCRIPT="$SLIME_DIR/examples/opsa/prepare-deepseek-r1-distill-pair.sh"
TEACHER_SCRIPT="$SLIME_DIR/examples/opsa/smoke-deepseek-r1-distill-teacher-scoring.sh"
E2E_SCRIPT="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-opd-smoke.sh"

for script in "$PREP_SCRIPT" "$TEACHER_SCRIPT" "$E2E_SCRIPT"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$LOG_DIR"

prep_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=04:00:00 \
  --job-name=dsr1-pair-prepare \
  --output="$LOG_DIR/dsr1-pair-prepare-%j.log" \
  "$PREP_SCRIPT")"

teacher_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=01:00:00 \
  --dependency="afterok:$prep_job" \
  --job-name=dsr1-teacher-smoke \
  --output="$LOG_DIR/dsr1-teacher-smoke-%j.log" \
  "$TEACHER_SCRIPT")"

e2e_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=01:00:00 \
  --dependency="afterok:$teacher_job" \
  --job-name=dsr1-opd-e2e-smoke \
  --output="$LOG_DIR/dsr1-opd-e2e-smoke-%j.log" \
  "$E2E_SCRIPT")"

printf 'prepare_job=%s\nteacher_scoring_job=%s\ne2e_smoke_job=%s\n' \
  "$prep_job" "$teacher_job" "$e2e_job"
