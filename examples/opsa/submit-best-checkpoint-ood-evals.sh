#!/usr/bin/env bash
set -euo pipefail

# Submit one independent four-GPU eval-only job per retained best checkpoint.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-best-checkpoint.sh"
MANIFEST="${MANIFEST:-$SLIME_DIR/examples/opsa/opsa-best-checkpoints.tsv}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
DEPENDENCY_JOB_ID="${DEPENDENCY_JOB_ID:-}"

[[ -x "$RUNNER" ]] || { echo "ERROR: runner is not executable: $RUNNER" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "ERROR: missing manifest: $MANIFEST" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs"

SBATCH_DEPENDENCY_ARGS=()
if [[ -n "$DEPENDENCY_JOB_ID" ]]; then
  SBATCH_DEPENDENCY_ARGS+=(--dependency="afterok:$DEPENDENCY_JOB_ID")
fi

while IFS=$'\t' read -r run_id display_name checkpoint_root best_step aime24_avg32; do
  [[ -n "$run_id" && "${run_id:0:1}" != "#" ]] || continue
  printf -v checkpoint_dir '%s/iter_%07d' "$checkpoint_root" "$best_step"
  [[ -d "$checkpoint_dir" ]] || {
    echo "ERROR: $run_id best checkpoint is missing: $checkpoint_dir" >&2
    exit 1
  }

  job_id="$(
    sbatch --parsable \
      -A "$ACCOUNT" \
      -p "$PARTITION" \
      --nodes=1 \
      --gres=gpu:4 \
      --time="$TIME_LIMIT" \
      "${SBATCH_DEPENDENCY_ARGS[@]}" \
      --job-name="eval-${run_id}" \
      --output="$OPSA_ROOT/logs/ood-eval-%x-%j.log" \
      --export="ALL,RUN_ID=$run_id,CHECKPOINT_ROOT=$checkpoint_root,CHECKPOINT_STEP=$best_step" \
      "$RUNNER"
  )"
  printf '%s\t%s\tstep=%s\tAIME24-Avg@32=%s\tjob=%s\n' \
    "$run_id" "$display_name" "$best_step" "$aime24_avg32" "$job_id"
done < "$MANIFEST"
