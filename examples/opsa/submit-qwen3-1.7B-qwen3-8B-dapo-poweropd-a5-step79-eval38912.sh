#!/usr/bin/env bash
set -euo pipefail

# Formal five-benchmark evaluation of the AIME24 Avg@8-selected PowerOPD
# alpha=5 checkpoint from the Qwen3-8B-DAPO teacher setting.  The four
# repeated-sampling benchmarks are split into two jobs; MATH500 runs at @1.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
CHECKPOINT_ROOT="$OPSA_ROOT/outputs/qwen3-1.7b-qwen3-8b-dapo-opd-poweropd-a5-all-100-s1234-avg8"
CHECKPOINT_STEP=79
RESULT_ROOT="$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-step79-eval38912"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
printf -v checkpoint_dir '%s/iter_%07d' "$CHECKPOINT_ROOT" "$CHECKPOINT_STEP"
[[ -f "$checkpoint_dir/metadata.json" ]] || { echo "ERROR: incomplete checkpoint $checkpoint_dir" >&2; exit 1; }
[[ ! -e "$RESULT_ROOT" ]] || { echo "ERROR: refusing to overwrite $RESULT_ROOT" >&2; exit 1; }

mkdir -p \
  "$OPSA_ROOT/logs" \
  "$RESULT_ROOT/aime-pair/rollout_data" \
  "$RESULT_ROOT/hmmt-amc-pair/rollout_data" \
  "$RESULT_ROOT/math500/rollout_data"

common_export="ALL,BASE_MODEL=0,CHECKPOINT_ROOT=$CHECKPOINT_ROOT,CHECKPOINT_STEP=$CHECKPOINT_STEP,ACTOR_GPUS=2,ROLLOUT_GPUS=2,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,SEED=1234,ROLLOUT_SEED=42,DISABLE_THINKING=1,ROLLOUT_MEM_FRACTION=0.75,DEBUG_EVAL_CHECKPOINT_INTERVAL=8"

aime_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --job-name=q8d-pw5-79-a16 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="$common_export,RUN_ID=q8d-poweropd-a5-step79-aime-pair,EVAL_SUITE=aime_pair,N_SAMPLES_PER_EVAL_PROMPT=16,DEBUG_DUMP=$RESULT_ROOT/aime-pair/rollout_data/{rollout_id}.pt" \
  "$RUNNER")"

hmmt_amc_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --job-name=q8d-pw5-79-ha16 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="$common_export,RUN_ID=q8d-poweropd-a5-step79-hmmt-amc,EVAL_SUITE=hmmt_amc_pair,N_SAMPLES_PER_EVAL_PROMPT=16,DEBUG_DUMP=$RESULT_ROOT/hmmt-amc-pair/rollout_data/{rollout_id}.pt" \
  "$RUNNER")"

math_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=04:00:00 \
  --job-name=q8d-pw5-79-m1 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="$common_export,RUN_ID=q8d-poweropd-a5-step79-math500,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=1,DEBUG_DUMP=$RESULT_ROOT/math500/rollout_data/{rollout_id}.pt" \
  "$RUNNER")"

printf 'AIME24/AIME25 Avg@16 job=%s\n' "$aime_job"
printf 'HMMT25/AMC23 Avg@16 job=%s\n' "$hmmt_amc_job"
printf 'MATH500 @1 job=%s\n' "$math_job"
printf 'results=%s\n' "$RESULT_ROOT"
