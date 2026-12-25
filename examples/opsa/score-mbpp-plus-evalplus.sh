#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
TOOLS_DIR="${MBPP_PLUS_TOOLS_DIR:-$OPSA_ROOT/tools/evalplus-v0.3.1}"
IMAGE="${EVALPLUS_IMAGE:-$TOOLS_DIR/evalplus-v0.3.1.sif}"
CACHE_DIR="${EVALPLUS_CACHE_DIR:-$TOOLS_DIR/cache}"
PROCESSOR="$SLIME_DIR/scripts/process_mbpp_plus_evalplus.py"

: "${RESULT_DIR:?RESULT_DIR is required}"
RAW_SAMPLES="${RAW_SAMPLES:-$RESULT_DIR/raw-samples.jsonl}"
SAMPLES_PER_TASK="${SAMPLES_PER_TASK:-4}"
PARALLEL="${EVALPLUS_PARALLEL:-${SLURM_CPUS_PER_TASK:-16}}"
SANITIZE_TIMEOUT_SECONDS="${EVALPLUS_SANITIZE_TIMEOUT_SECONDS:-5}"

[[ -f "$IMAGE" ]] || { echo "ERROR: missing EvalPlus image: $IMAGE" >&2; exit 1; }
[[ -f "$RAW_SAMPLES" ]] || { echo "ERROR: missing raw samples: $RAW_SAMPLES" >&2; exit 1; }
mkdir -p "$RESULT_DIR" "$CACHE_DIR"

CONTAINER_ARGS=(
  --containall
  --cleanenv
  --env HOME=/tmp
  --env XDG_CACHE_HOME=/cache
  --bind "$CACHE_DIR:/cache"
  --bind "$RESULT_DIR:/work"
  --bind "$PROCESSOR:/opt/process_mbpp_plus_evalplus.py:ro"
)

apptainer exec "${CONTAINER_ARGS[@]}" "$IMAGE" \
  python /opt/process_mbpp_plus_evalplus.py sanitize \
  --raw /work/"$(basename "$RAW_SAMPLES")" \
  --output /work/samples.jsonl \
  --samples-per-task "$SAMPLES_PER_TASK" \
  --timeout-seconds "$SANITIZE_TIMEOUT_SECONDS"

apptainer exec "${CONTAINER_ARGS[@]}" "$IMAGE" \
  evalplus.evaluate \
  --dataset mbpp \
  --samples /work/samples.jsonl \
  --parallel "$PARALLEL"

apptainer exec "${CONTAINER_ARGS[@]}" "$IMAGE" \
  python /opt/process_mbpp_plus_evalplus.py summarize \
  --results /work/samples_eval_results.json \
  --output /work/summary.json \
  --samples-per-task "$SAMPLES_PER_TASK"

echo "MBPP+ EvalPlus scoring complete: $RESULT_DIR/summary.json"
