#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
MIN_FREE_GIB="${MIN_FREE_GIB:-90}"
RUNNER="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-justrl-opd-study.sh"

VANILLA_RUN="deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234"
GEOMETRY_RUN="deepseek-r1-distill-opd-geometry-corrected-justrl-teacher-200-s1234"
BERNOULLI_RUN="deepseek-r1-distill-opd-bernoulli-justrl-teacher-200-s1234"

check_checkpoint() {
  local run_name="$1"
  local expected_step="$2"
  local tracker="$OPSA_ROOT/outputs/$run_name/latest_checkpointed_iteration.txt"
  [[ -f "$tracker" ]] || { echo "ERROR: missing checkpoint tracker: $tracker" >&2; exit 1; }
  local actual_step
  actual_step="$(tr -d '[:space:]' < "$tracker")"
  [[ "$actual_step" == "$expected_step" ]] || {
    echo "ERROR: $run_name expected step $expected_step, found $actual_step" >&2
    exit 1
  }
  [[ -d "$OPSA_ROOT/outputs/$run_name/iter_$(printf '%07d' "$expected_step")" ]] || {
    echo "ERROR: checkpoint directory for $run_name step $expected_step is missing" >&2
    exit 1
  }
}

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
check_checkpoint "$VANILLA_RUN" 399
check_checkpoint "$GEOMETRY_RUN" 199
check_checkpoint "$BERNOULLI_RUN" 79

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < MIN_FREE_GIB )); then
  echo "ERROR: only ${available_gib} GiB free; require at least ${MIN_FREE_GIB} GiB" >&2
  exit 1
fi

mkdir -p "$OPSA_ROOT/logs"
common=(
  --account="$ACCOUNT"
  --partition="$PARTITION"
  --nodes=1
  --gpus=4
  --time=24:00:00
)

vanilla_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=dsr1-jrl-van600 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-vanilla600-%j.log" \
  --export="ALL,RUN_NAME=$VANILLA_RUN,NUM_ROLLOUT=600,OPD_LOSS_TYPE=vanilla,OPD_TOKEN_FILTER=all,OVERRIDE_OPT_PARAM_SCHEDULER=1" \
  "$RUNNER")"

geometry_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=dsr1-jrl-geom400 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-geometry400-%j.log" \
  --export="ALL,RUN_NAME=$GEOMETRY_RUN,NUM_ROLLOUT=400,OPD_LOSS_TYPE=geometry_corrected,OPD_TOKEN_FILTER=all,OVERRIDE_OPT_PARAM_SCHEDULER=1" \
  "$RUNNER")"

bernoulli_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=dsr1-jrl-bern400 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-bernoulli400-%j.log" \
  --export="ALL,RUN_NAME=$BERNOULLI_RUN,NUM_ROLLOUT=400,OPD_LOSS_TYPE=bernoulli,OPD_BERNOULLI_CLIP=0.0,OPD_TOKEN_FILTER=all,OVERRIDE_OPT_PARAM_SCHEDULER=1" \
  "$RUNNER")"

printf 'vanilla_to_599=%s\ngeometry_to_399=%s\nbernoulli_to_399=%s\n' \
  "$vanilla_job" "$geometry_job" "$bernoulli_job"
