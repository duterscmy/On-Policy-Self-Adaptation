#!/usr/bin/env bash
set -euo pipefail

# First finish step-19 AIME24 Avg@32 evaluation without a co-located teacher,
# then resume Hybrid OPD training from step 20 through step 199.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
CONT_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-hybrid-p0p5-continue-from19.sh"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUN_ID=hybrid-p05-step19-resume

for runner in "$EVAL_RUNNER" "$CONT_RUNNER"; do
  [[ -x "$runner" ]] || { echo "ERROR: missing executable: $runner" >&2; exit 1; }
done
[[ -d "$SAVE_DIR/iter_0000019" ]] || { echo "ERROR: missing step-19 checkpoint" >&2; exit 1; }
[[ "$(tr -d '[:space:]' < "$SAVE_DIR/latest_checkpointed_iteration.txt")" == "19" ]] || {
  echo "ERROR: latest Hybrid checkpoint is not step 19" >&2
  exit 1
}

mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/results/$RUN_ID"

eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=06:00:00 \
  --job-name=hyb19-eval32 \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=$RUN_ID,CHECKPOINT_ROOT=$SAVE_DIR,CHECKPOINT_STEP=19,BASE_MODEL=0,EVAL_SUITE=aime24,N_SAMPLES_PER_EVAL_PROMPT=32,EVAL_MAX_RESPONSE_LEN=32768,EVAL_TEMPERATURE=0.7,EVAL_TOP_P=0.8,EVAL_TOP_K=20,ROLLOUT_MEM_FRACTION=0.55,DISABLE_THINKING=1,SEED=1234,ROLLOUT_SEED=42,DEBUG_DUMP=$OPSA_ROOT/results/$RUN_ID/step19-aime24-avg32-{rollout_id}.pt,DEBUG_EVAL_CHECKPOINT_INTERVAL=8" \
  "$EVAL_RUNNER")"

step19_eval_log="$OPSA_ROOT/logs/eval-$RUN_ID-aime24-k32-rseed42-$eval_job.log"
train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --dependency="afterok:$eval_job" \
  --job-name=hybrid-resume \
  --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,STEP19_EVAL_LOG=$step19_eval_log" \
  "$CONT_RUNNER")"

printf 'step19-eval=%s log=%s\n' "$eval_job" "$step19_eval_log"
printf 'resume-training=%s dependency=afterok:%s log=%s\n' \
  "$train_job" "$eval_job" "$OPSA_ROOT/logs/hybrid-resume-$train_job.log"
printf 'save-dir=%s\n' "$SAVE_DIR"
