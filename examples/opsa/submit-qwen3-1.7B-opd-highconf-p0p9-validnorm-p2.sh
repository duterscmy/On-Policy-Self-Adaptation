#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-highconf-p0p9-validnorm-formal.sh"

[[ -x "$RUNNER" ]] || { echo "ERROR: missing executable $RUNNER" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

# Toy causal experiment: keep exactly the pS>0.9 tokens in both runs.  The
# suppression-corrected run removes Vanilla's sampled-logit (1-pS) factor via
# the log-odds surrogate, then uses the completed frozen-rollout calibration to
# match its initial full-parameter gradient norm to high-confidence Vanilla.
specs=(
  "vanilla:1.0:100:opd-highconf-p0p9-validnorm-vanilla-100-s1234-avg8:hc-v-100"
  "geometry_corrected:0.01860396271498488:100:opd-highconf-p0p9-validnorm-suppression-corrected-100-s1234-avg8:hc-sc-100"
)

for spec in "${specs[@]}"; do
  IFS=: read -r loss_type coefficient steps run_name job_name <<<"$spec"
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
  printf '%s=%s steps=%s coef=%s save=%s\n' "$loss_type" "$job_id" "$steps" "$coefficient" "$save_dir"
done
