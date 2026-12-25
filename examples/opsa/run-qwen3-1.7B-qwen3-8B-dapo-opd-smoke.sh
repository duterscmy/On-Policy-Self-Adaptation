#!/usr/bin/env bash
set -euo pipefail

# One-step, four-GPU, no-thinking Vanilla OPD smoke:
# Qwen3-1.7B -> pb09204048/Qwen3-8B-DAPO-iter449-disable-thinking.
# Keep the same lengths as the prior Qwen3-1.7B -> Qwen3-8B experiments.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
BASE_SMOKE="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-qwen3-8B-vanilla-opd-smoke.sh"

export TEACHER_HF_REPO="${TEACHER_HF_REPO:-pb09204048/Qwen3-8B-DAPO-iter449-disable-thinking}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Qwen3-8B-DAPO-iter449-disable-thinking}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-dapo-smoke}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-8192}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.20}"
export OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.20}"

[[ -x "$BASE_SMOKE" ]] || { echo "ERROR: missing executable $BASE_SMOKE" >&2; exit 1; }

exec bash "$BASE_SMOKE"
