#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
MIN_FREE_GIB="${MIN_FREE_GIB:-200}"
RUNNER="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-justrl-opd-study.sh"

VANILLA_RUN="deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234"
GEOMETRY_RUN="deepseek-r1-distill-opd-geometry-corrected-justrl-teacher-200-s1234"
BERNOULLI_RUN="deepseek-r1-distill-opd-bernoulli-justrl-teacher-200-s1234"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable runner: $RUNNER" >&2; exit 1; }
[[ -f "$OPSA_ROOT/outputs/$VANILLA_RUN/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: resumable Vanilla checkpoint is missing" >&2
  exit 1
}
for new_run in "$GEOMETRY_RUN" "$BERNOULLI_RUN"; do
  [[ ! -e "$OPSA_ROOT/outputs/$new_run" ]] || {
    echo "ERROR: refusing to reuse existing new-run directory: $OPSA_ROOT/outputs/$new_run" >&2
    exit 1
  }
done

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < MIN_FREE_GIB )); then
  echo "ERROR: only ${available_gib} GiB free; require at least ${MIN_FREE_GIB} GiB for three best+last runs" >&2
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
  --job-name=dsr1-jrl-van400 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-vanilla400-%j.log" \
  --export="ALL,RUN_NAME=$VANILLA_RUN,NUM_ROLLOUT=400,OPD_LOSS_TYPE=vanilla,OPD_TOKEN_FILTER=all,OVERRIDE_OPT_PARAM_SCHEDULER=1" \
  "$RUNNER")"

geometry_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=dsr1-jrl-geom200 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-geometry200-%j.log" \
  --export="ALL,RUN_NAME=$GEOMETRY_RUN,NUM_ROLLOUT=200,OPD_LOSS_TYPE=geometry_corrected,OPD_TOKEN_FILTER=all" \
  "$RUNNER")"

bernoulli_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=dsr1-jrl-bern200 \
  --output="$OPSA_ROOT/logs/study-dsr1-justrl-bernoulli200-%j.log" \
  --export="ALL,RUN_NAME=$BERNOULLI_RUN,NUM_ROLLOUT=200,OPD_LOSS_TYPE=bernoulli,OPD_BERNOULLI_CLIP=0.0,OPD_TOKEN_FILTER=all" \
  "$RUNNER")"

printf 'vanilla_continuation=%s\ngeometry_corrected=%s\nbernoulli=%s\n' \
  "$vanilla_job" "$geometry_job" "$bernoulli_job"
