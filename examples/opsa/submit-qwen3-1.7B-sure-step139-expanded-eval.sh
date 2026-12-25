#!/usr/bin/env bash
set -euo pipefail

# Evaluate the retained SuRe step-139 checkpoint on the four benchmarks not
# used for checkpoint selection. Run the three Avg@32 datasets and MATH500@4
# independently so they can schedule in parallel and keep separate resumable dumps.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-opd-sure-a1-all-200-s1234"
CHECKPOINT_STEP=139
RESULT_ROOT="$OPSA_ROOT/results/qwen3-1.7b-4b-sure-a1-step139-expanded-32768"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -d "$checkpoint_dir" ]] || { echo "ERROR: missing checkpoint $checkpoint_dir" >&2; exit 1; }
[[ ! -e "$RESULT_ROOT" ]] || { echo "ERROR: refusing to overwrite $RESULT_ROOT" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$RESULT_ROOT/remaining32/rollout_data" "$RESULT_ROOT/math500/rollout_data"

remaining_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --job-name=sure139-ood32 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=sure-a1-step139-remaining32,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,EVAL_SUITE=remaining32,N_SAMPLES_PER_EVAL_PROMPT=32,EVAL_MAX_RESPONSE_LEN=32768,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_DUMP=$RESULT_ROOT/remaining32/rollout_data/{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$RUNNER")"

math_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --job-name=sure139-math4 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=sure-a1-step139-math500,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=4,EVAL_MAX_RESPONSE_LEN=32768,ROLLOUT_SEED=42,DISABLE_THINKING=1,DEBUG_DUMP=$RESULT_ROOT/math500/rollout_data/{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$RUNNER")"

printf 'AIME25/HMMT25/AMC23 Avg@32 job=%s log=%s\n' \
  "$remaining_job" "$OPSA_ROOT/logs/sure139-ood32-$remaining_job.log"
printf 'MATH500 Avg@4 job=%s log=%s\n' \
  "$math_job" "$OPSA_ROOT/logs/sure139-math4-$math_job.log"
printf 'results=%s\n' "$RESULT_ROOT"

