#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
SCORE_RUNNER="$SLIME_DIR/examples/opsa/run-fixed-base-topk-score.sh"
ANALYSIS_RUNNER="$SLIME_DIR/examples/opsa/run-fixed-base-topk-analysis.sh"
Q8D_RESULT_DIR="${Q8D_RESULT_DIR:-$OPSA_ROOT/results/fixed-base-topk-qwen1.7b-to-qwen3-8b-dapo}"
DEEPSEEK_RESULT_DIR="${DEEPSEEK_RESULT_DIR:-$OPSA_ROOT/results/fixed-base-topk-deepseek1.5b-to-deepseek7b}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-2}"
TIME_LIMIT="${TIME_LIMIT:-03:00:00}"

for script in "$SCORE_RUNNER" "$ANALYSIS_RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: missing executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs" "$Q8D_RESULT_DIR" "$DEEPSEEK_RESULT_DIR"

common=(
  --account="$ACCOUNT"
  --partition="$PARTITION"
  --nodes=1
  --gpus=1
  --cpus-per-task=32
  --mem=160G
  --time="$TIME_LIMIT"
  --array="0-6%$ARRAY_CONCURRENCY"
)

q8d_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=topk-q8d \
  --output="$OPSA_ROOT/logs/topk-q8d-%A_%a.log" \
  --export="ALL,SETTING=q8d,RESULT_DIR=$Q8D_RESULT_DIR" \
  "$SCORE_RUNNER")"

deepseek_job="$(sbatch --parsable \
  "${common[@]}" \
  --job-name=topk-ds7 \
  --output="$OPSA_ROOT/logs/topk-ds7-%A_%a.log" \
  --export="ALL,SETTING=deepseek7b,RESULT_DIR=$DEEPSEEK_RESULT_DIR" \
  "$SCORE_RUNNER")"

analysis_job="$(sbatch --parsable \
  --account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --gpus=1 \
  --cpus-per-task=8 --mem=64G --time=00:30:00 \
  --dependency="afterok:$q8d_job:$deepseek_job" \
  --job-name=topk-fixed-sum \
  --output="$OPSA_ROOT/logs/topk-fixed-sum-%j.log" \
  --export="ALL,Q8D_RESULT_DIR=$Q8D_RESULT_DIR,DEEPSEEK_RESULT_DIR=$DEEPSEEK_RESULT_DIR" \
  "$ANALYSIS_RUNNER")"

printf 'qwen3-1.7b -> qwen3-8b-dapo score array: %s (7 x 1 GPU, max %s concurrent)\n' "$q8d_job" "$ARRAY_CONCURRENCY"
printf 'deepseek-1.5b -> deepseek-7b score array: %s (7 x 1 GPU, max %s concurrent)\n' "$deepseek_job" "$ARRAY_CONCURRENCY"
printf 'combined CSV analysis: %s (afterok:%s:%s)\n' "$analysis_job" "$q8d_job" "$deepseek_job"
printf 'q8d output: %s/topk_overlap_base.csv\n' "$Q8D_RESULT_DIR"
printf 'deepseek output: %s/topk_overlap_base.csv\n' "$DEEPSEEK_RESULT_DIR"
