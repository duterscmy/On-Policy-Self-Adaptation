#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
LOG_DIR="$OPSA_ROOT/logs"
STUDENT_HF="$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B"
TEACHER_HF="$OPSA_ROOT/models/JustRL-DeepSeek-1.5B"
REPORT_DIR="$OPSA_ROOT/results/deepseek-r1-distill-justrl-teacher"

PREP_SCRIPT="$SLIME_DIR/examples/opsa/prepare-deepseek-r1-distill-justrl-teacher.sh"
TEACHER_SCRIPT="$SLIME_DIR/examples/opsa/smoke-deepseek-r1-distill-teacher-scoring.sh"
E2E_SCRIPT="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-justrl-opd-smoke.sh"

for script in "$PREP_SCRIPT" "$TEACHER_SCRIPT" "$E2E_SCRIPT"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$LOG_DIR" "$REPORT_DIR"

prep_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=01:00:00 \
  --job-name=justrl-teacher-prep \
  --output="$LOG_DIR/justrl-teacher-prep-%j.log" \
  "$PREP_SCRIPT")"

teacher_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=01:00:00 \
  --dependency="afterok:$prep_job" \
  --export="ALL,STUDENT_HF=$STUDENT_HF,TEACHER_HF=$TEACHER_HF,REPORT_DIR=$REPORT_DIR,TEACHER_LOG_TAG=justrl-deepseek-1.5b" \
  --job-name=justrl-teacher-score \
  --output="$LOG_DIR/justrl-teacher-score-%j.log" \
  "$TEACHER_SCRIPT")"

e2e_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=01:00:00 \
  --dependency="afterok:$teacher_job" \
  --job-name=justrl-opd-e2e-smoke \
  --output="$LOG_DIR/justrl-opd-e2e-smoke-%j.log" \
  "$E2E_SCRIPT")"

printf 'prepare_job=%s\nteacher_scoring_job=%s\ne2e_smoke_job=%s\n' \
  "$prep_job" "$teacher_job" "$e2e_job"
