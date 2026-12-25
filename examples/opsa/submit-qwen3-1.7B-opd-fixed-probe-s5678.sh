#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/opd-fixed-probe-s5678}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-fixed-probe.sh"
SUMMARIZER="$SLIME_DIR/examples/opsa/summarize-qwen3-1.7B-opd-fixed-probe.sh"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-4}"
SMOKE_JOB_ID="${SMOKE_JOB_ID:-}"

mkdir -p "$OPSA_ROOT/logs" "$PROBE_DIR"

common=(
  --account="$ACCOUNT"
  --partition="$PARTITION"
  --nodes=1
  --gpus=4
  --time="$TIME_LIMIT"
)
dependency=()
if [[ -n "$SMOKE_JOB_ID" ]]; then
  dependency=(--dependency="afterok:$SMOKE_JOB_ID")
fi

step39_job="$(sbatch --parsable \
  "${common[@]}" \
  "${dependency[@]}" \
  --job-name=opd-probe-s2-39 \
  --output="$OPSA_ROOT/logs/slurm-opd-probe-s2-step39-%j.out" \
  --export="ALL,PROBE_TARGET=step39,PROBE_DIR=$PROBE_DIR,N_SAMPLES_PER_EVAL_PROMPT=$N_SAMPLES_PER_EVAL_PROMPT" \
  "$RUNNER")"

fixed_dump="$PROBE_DIR/generated_step39/rollout_data/eval_0.pt"
base_job="$(sbatch --parsable \
  "${common[@]}" \
  --dependency="afterok:$step39_job" \
  --job-name=opd-probe-s2-base \
  --output="$OPSA_ROOT/logs/slurm-opd-probe-s2-base-%j.out" \
  --export="ALL,PROBE_TARGET=base,PROBE_DIR=$PROBE_DIR,N_SAMPLES_PER_EVAL_PROMPT=$N_SAMPLES_PER_EVAL_PROMPT,OPD_FIXED_PROBE_SOURCE_DUMP=$fixed_dump,OPD_FIXED_PROBE_SCORE_OUTPUT=$PROBE_DIR/cross_step39_scored_by_base.pt" \
  "$RUNNER")"

final_job="$(sbatch --parsable \
  "${common[@]}" \
  --dependency="afterok:$step39_job" \
  --job-name=opd-probe-s2-199 \
  --output="$OPSA_ROOT/logs/slurm-opd-probe-s2-step199-%j.out" \
  --export="ALL,PROBE_TARGET=step199,PROBE_DIR=$PROBE_DIR,N_SAMPLES_PER_EVAL_PROMPT=$N_SAMPLES_PER_EVAL_PROMPT,OPD_FIXED_PROBE_SOURCE_DUMP=$fixed_dump,OPD_FIXED_PROBE_SCORE_OUTPUT=$PROBE_DIR/cross_step39_scored_by_step199.pt" \
  "$RUNNER")"

summary_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=1 \
  --time=00:30:00 \
  --dependency="afterok:$base_job:$final_job" \
  --job-name=opd-probe-s2-summary \
  --output="$OPSA_ROOT/logs/slurm-opd-probe-s2-summary-%j.out" \
  --export="ALL,PROBE_DIR=$PROBE_DIR" \
  "$SUMMARIZER")"

echo "step39=$step39_job"
echo "base=$base_job"
echo "step199=$final_job"
echo "summary=$summary_job"
