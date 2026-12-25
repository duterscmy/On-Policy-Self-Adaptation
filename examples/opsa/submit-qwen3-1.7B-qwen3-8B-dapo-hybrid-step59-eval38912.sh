#!/usr/bin/env bash
set -euo pipefail

# Formal five-benchmark evaluation of the AIME24 Avg@8-selected Mixed
# Vanilla+Bernoulli checkpoint from the Qwen3-8B-DAPO teacher setting.
# Repeated-sampling benchmarks are split into two independent four-GPU jobs;
# MATH500 runs separately at @1.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-hybrid-p0p5-all-200-s1234-avg8"
CHECKPOINT_STEP=59
RESULT_ROOT="$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-dapo-hybrid-step59-eval38912"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -d "$checkpoint_dir" ]] || { echo "ERROR: missing checkpoint $checkpoint_dir" >&2; exit 1; }
[[ ! -e "$RESULT_ROOT" ]] || { echo "ERROR: refusing to overwrite $RESULT_ROOT" >&2; exit 1; }

mkdir -p \
  "$OPSA_ROOT/logs" \
  "$RESULT_ROOT/aime-pair/rollout_data" \
  "$RESULT_ROOT/hmmt-amc-pair/rollout_data" \
  "$RESULT_ROOT/math500/rollout_data"

aime_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8d-hyb59-aime16 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=q8d-hybrid-step59-aime-pair,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,EVAL_SUITE=aime_pair,N_SAMPLES_PER_EVAL_PROMPT=16,EVAL_MAX_RESPONSE_LEN=38912,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_DUMP=$RESULT_ROOT/aime-pair/rollout_data/{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$RUNNER")"

hmmt_amc_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8d-hyb59-ha16 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=q8d-hybrid-step59-hmmt-amc,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,EVAL_SUITE=hmmt_amc_pair,N_SAMPLES_PER_EVAL_PROMPT=16,EVAL_MAX_RESPONSE_LEN=38912,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_DUMP=$RESULT_ROOT/hmmt-amc-pair/rollout_data/{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$RUNNER")"

math_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q8d-hyb59-math1 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=q8d-hybrid-step59-math500,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=1,EVAL_MAX_RESPONSE_LEN=38912,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_DUMP=$RESULT_ROOT/math500/rollout_data/{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$RUNNER")"

printf 'AIME24/AIME25 Avg@16 job=%s log=%s\n' \
  "$aime_job" "$OPSA_ROOT/logs/q8d-hyb59-aime16-$aime_job.log"
printf 'HMMT25/AMC23 Avg@16 job=%s log=%s\n' \
  "$hmmt_amc_job" "$OPSA_ROOT/logs/q8d-hyb59-ha16-$hmmt_amc_job.log"
printf 'MATH500 @1 job=%s log=%s\n' \
  "$math_job" "$OPSA_ROOT/logs/q8d-hyb59-math1-$math_job.log"
printf 'results=%s\n' "$RESULT_ROOT"
