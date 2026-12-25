#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
REQUESTED_GPUS="${REQUESTED_GPUS:-4}"
DEPENDENCY="${DEPENDENCY:-}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-highconf-one-step-causal.sh"

mkdir -p "$OPSA_ROOT/logs"
dependency_args=()
if [[ -n "$DEPENDENCY" ]]; then
  dependency_args+=(--dependency="afterok:$DEPENDENCY")
fi

for spec in "0.5:0p5" "0.9:0p9"; do
  threshold="${spec%%:*}"
  tag="${spec##*:}"
  job_id="$(sbatch --parsable \
    --account="$ACCOUNT" \
    --partition="$PARTITION" \
    --nodes=1 \
    --gpus="$REQUESTED_GPUS" \
    --time="$TIME_LIMIT" \
    --job-name="opd-hc-${tag}" \
    --output="$OPSA_ROOT/logs/slurm-opd-highconf-one-step-${tag}-%j.out" \
    "${dependency_args[@]}" \
    --export=ALL,HIGH_CONF_THRESHOLD="$threshold",THRESHOLD_TAG="$tag" \
    "$RUNNER")"
  echo "highconf_${tag}=$job_id"
done
