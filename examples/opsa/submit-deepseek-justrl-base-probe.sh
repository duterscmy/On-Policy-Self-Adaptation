#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
PROBE_DIR="${PROBE_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-justrl-base-probe-s1234}"
RUNNER="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-opd-fixed-probe.sh"
SUMMARIZER="$SLIME_DIR/examples/opsa/summarize-deepseek-justrl-base-probe.sh"
TEACHER="$OPSA_ROOT/models/JustRL-DeepSeek-1.5B"

for path in "$RUNNER" "$SUMMARIZER" "$TEACHER"; do
  [[ -e "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs" "$PROBE_DIR"

probe_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=4 \
  --time=12:00:00 \
  --job-name=dsr1-justrl-probe \
  --output="$OPSA_ROOT/logs/slurm-dsr1-justrl-probe-%j.out" \
  --export="ALL,PROBE_TARGET=base,PROBE_DIR=$PROBE_DIR,OPD_TEACHER_MODEL=$TEACHER,N_SAMPLES_PER_EVAL_PROMPT=4,EVAL_MAX_RESPONSE_LEN=16384,EVAL_TEMPERATURE=1.0,EVAL_TOP_P=1.0,EVAL_TOP_K=-1,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_FIXED_PROBE_CONCURRENCY=2" \
  "$RUNNER")"

summary_job="$(sbatch --parsable \
  --account="$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --gpus=1 \
  --time=01:00:00 \
  --dependency="afterok:$probe_job" \
  --job-name=dsr1-justrl-plots \
  --output="$OPSA_ROOT/logs/slurm-dsr1-justrl-plots-%j.out" \
  --export="ALL,PROBE_DIR=$PROBE_DIR" \
  "$SUMMARIZER")"

printf 'probe_job=%s\nsummary_job=%s\nprobe_dir=%s\n' "$probe_job" "$summary_job" "$PROBE_DIR"
