#!/usr/bin/env bash
set -euo pipefail

# Formal DeepSeek-R1-Distill-Qwen-1.5B -> Skywork-OR1-Math-7B study.
# The caller selects OPD_LOSS_TYPE and RUN_NAME.

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export OPD_TEACHER_MODEL="${OPD_TEACHER_MODEL:-$OPSA_ROOT/models/Skywork-OR1-Math-7B}"
: "${RUN_NAME:?RUN_NAME is required}"

export NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-12000}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-16}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-20}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.6}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"
export NO_SAVE_OPTIM=1
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.25}"
export OPD_TEACHER_LOG="${OPD_TEACHER_LOG:-$OPSA_ROOT/logs/skywork-or1-math7b-teacher-${SLURM_JOB_ID:-manual}.log}"

bash "$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-opd-study.sh"

# The live retention monitor keeps best+last for safe recovery. Once a run has
# completed, remove the extra final checkpoint and retain only the best model.
python3 "$SLIME_DIR/scripts/retain_best_checkpoint.py" \
  --save-dir "$OPSA_ROOT/outputs/$RUN_NAME" \
  --log-file "$OPSA_ROOT/logs/$RUN_NAME-${SLURM_JOB_ID:-manual}.log" \
  --metric eval/aime \
  --best-only \
  --apply

