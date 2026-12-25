#!/usr/bin/env bash
set -euo pipefail

# Formal 200-step Vanilla OPD run with the DeepSeek-R1-Distill-Qwen-1.5B
# student and the same-size JustRL-DeepSeek-1.5B teacher. All other training
# and evaluation settings come from the validated DeepSeek study wrapper.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/JustRL-DeepSeek-1.5B}"
export OPD_LOSS_TYPE="${OPD_LOSS_TYPE:-vanilla}"
export OPD_TOKEN_FILTER="${OPD_TOKEN_FILTER:-all}"
export RUN_NAME="${RUN_NAME:-deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234}"
export OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/justrl-deepseek-1.5b-teacher-${SLURM_JOB_ID:-manual}.log}"

exec bash "$OPSA_ROOT/slime-upstream/examples/opsa/run-deepseek-r1-distill-opd-study.sh"
