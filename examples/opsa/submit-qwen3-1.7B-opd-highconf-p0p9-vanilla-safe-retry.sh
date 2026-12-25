#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-highconf-p0p9-validnorm-formal.sh"
RUN_NAME="opd-highconf-p0p9-validnorm-vanilla-100-s1234-avg8"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
[[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]] || {
  echo "ERROR: refusing to overwrite $SAVE_DIR" >&2
  exit 1
}
mkdir -p "$OPSA_ROOT/logs"

job_id="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=24:00:00 \
  --job-name=hc-v100-r3 \
  --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,OPD_LOSS_TYPE=vanilla,OPD_KL_COEF=1.0,NUM_ROLLOUT=100,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,ROLLOUT_MEM_FRACTION=0.25,SGLANG_SERVER_CONCURRENCY=8,OPD_TEACHER_MEM_FRACTION=0.20,OPD_TEACHER_DISABLE_CUDA_GRAPH=1" \
  "$RUNNER")"

printf 'highconf_vanilla_safe_retry=%s save=%s\n' "$job_id" "$SAVE_DIR"
