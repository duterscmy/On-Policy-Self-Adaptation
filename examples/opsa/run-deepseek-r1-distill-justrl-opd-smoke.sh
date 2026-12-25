#!/usr/bin/env bash
set -euo pipefail

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/JustRL-DeepSeek-1.5B}"
export RUN_NAME="${RUN_NAME:-deepseek-r1-distill-justrl-teacher-opd-smoke}"
export OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/justrl-deepseek-1.5b-teacher-e2e-${SLURM_JOB_ID:-manual}.log}"

exec bash "$OPSA_ROOT/slime-upstream/examples/opsa/run-deepseek-r1-distill-opd-smoke.sh"
