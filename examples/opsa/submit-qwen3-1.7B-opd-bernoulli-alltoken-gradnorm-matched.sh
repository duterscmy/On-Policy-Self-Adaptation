#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-alltoken-gradnorm-matched-formal.sh"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

# Frozen-rollout full-parameter gradient norms:
#   Vanilla, coef=1.0:             8.1392762573
#   Bernoulli, coef=1.0:           9.9925883483
#   Bernoulli, coef=0.8145313280:  8.1383786900
loss_type=bernoulli
coefficient=0.8145313279799503
steps=100
run_name=opd-bernoulli-alltoken-gradnorm-matched-100-s1234-avg8
job_name=bern-gm-100
save_dir="$OPSA_ROOT/outputs/qwen3-1.7b-$run_name"

[[ ! -e "$save_dir/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: output already contains a checkpoint: $save_dir" >&2
  exit 1
}

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --job-name="$job_name" \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,OPD_LOSS_TYPE=$loss_type,OPD_KL_COEF=$coefficient,NUM_ROLLOUT=$steps,RUN_NAME=$run_name,SAVE_DIR=$save_dir" \
  "$RUNNER")"

printf 'bernoulli_alltoken_gradnorm_matched=%s steps=%s coef=%s save=%s\n' \
  "$job_id" "$steps" "$coefficient" "$save_dir"
