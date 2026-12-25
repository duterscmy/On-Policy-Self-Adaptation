#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-opd-fixed-probe-s1234}"
RUNNER="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-opd-fixed-probe.sh"
SUMMARIZER="$SLIME_DIR/examples/opsa/summarize-deepseek-r1-distill-opd-fixed-probe.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-4}"
EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-16384}"
UPSTREAM_JOB_ID="${UPSTREAM_JOB_ID:-}"

mkdir -p "$OPSA_ROOT/logs" "$PROBE_DIR"

common=(
  --account="$ACCOUNT"
  --partition="$PARTITION"
  --nodes=1
  --gpus=4
  --time="$TIME_LIMIT"
)
upstream_dependency=()
if [[ -n "$UPSTREAM_JOB_ID" ]]; then
  upstream_dependency=(--dependency="afterany:$UPSTREAM_JOB_ID")
fi

base_job="$(sbatch --parsable \
  "${common[@]}" \
  "${upstream_dependency[@]}" \
  --job-name=dsr1-probe-base \
  --output="$OPSA_ROOT/logs/slurm-dsr1-probe-base-%j.out" \
  --export="ALL,PROBE_TARGET=base,PROBE_DIR=$PROBE_DIR,N_SAMPLES_PER_EVAL_PROMPT=$N_SAMPLES_PER_EVAL_PROMPT,EVAL_MAX_RESPONSE_LEN=$EVAL_MAX_RESPONSE_LEN,EVAL_TEMPERATURE=1.0,EVAL_TOP_P=1.0,EVAL_TOP_K=-1" \
  "$RUNNER")"

fixed_dump="$PROBE_DIR/generated_base/rollout_data/eval_0.pt"
step99_job="$(sbatch --parsable \
  "${common[@]}" \
  --dependency="afterok:$base_job" \
  --job-name=dsr1-probe-s99 \
  --output="$OPSA_ROOT/logs/slurm-dsr1-probe-step99-%j.out" \
  --export="ALL,PROBE_TARGET=step99,PROBE_DIR=$PROBE_DIR,N_SAMPLES_PER_EVAL_PROMPT=1,EVAL_MAX_RESPONSE_LEN=1,EVAL_TEMPERATURE=1.0,EVAL_TOP_P=1.0,EVAL_TOP_K=-1,OPD_FIXED_PROBE_SOURCE_DUMP=$fixed_dump,OPD_FIXED_PROBE_SCORE_OUTPUT=$PROBE_DIR/cross_base_scored_by_step99.pt,OPD_FIXED_PROBE_RESCORE_TEACHER=0" \
  "$RUNNER")"

summary_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=1 \
  --time=01:00:00 \
  --dependency="afterok:$step99_job" \
  --job-name=dsr1-probe-summary \
  --output="$OPSA_ROOT/logs/slurm-dsr1-probe-summary-%j.out" \
  --export="ALL,PROBE_DIR=$PROBE_DIR" \
  "$SUMMARIZER")"

echo "base=$base_job"
echo "step99=$step99_job"
echo "summary=$summary_job"
