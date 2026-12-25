#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
DATA_DIR="${MBPP_PLUS_DATA_DIR:-$OPSA_ROOT/data/mbpp-plus}"
TOOLS_DIR="${MBPP_PLUS_TOOLS_DIR:-$OPSA_ROOT/tools/evalplus-v0.3.1}"
IMAGE="${EVALPLUS_IMAGE:-$TOOLS_DIR/evalplus-v0.3.1.sif}"
CACHE_DIR="${EVALPLUS_CACHE_DIR:-$TOOLS_DIR/cache}"
DEFINITION="$SLIME_DIR/examples/opsa/evalplus-v0.3.1-arm64.def"
PROCESSOR="$SLIME_DIR/scripts/process_mbpp_plus_evalplus.py"
RENDERER="$SLIME_DIR/scripts/prepare_mbpp_plus_eval_data.py"
TOKENIZER="${HF_CKPT:-$OPSA_ROOT/models/Qwen3-1.7B}"

mkdir -p "$DATA_DIR" "$TOOLS_DIR" "$CACHE_DIR" "$OPSA_ROOT/logs"

python3 -m py_compile \
  "$PROCESSOR" \
  "$RENDERER" \
  "$SLIME_DIR/scripts/export_mbpp_plus_rollout.py" \
  "$SLIME_DIR/scripts/generate_mbpp_plus_sglang.py"

rebuild_image=0
if [[ ! -f "$IMAGE" ]]; then
  rebuild_image=1
elif ! apptainer exec --cleanenv "$IMAGE" true >/dev/null 2>&1; then
  rebuild_image=1
fi
if (( rebuild_image )); then
  temporary="$IMAGE.tmp-${SLURM_JOB_ID:-manual}"
  rm -f "$temporary"
  apptainer build --fakeroot "$temporary" "$DEFINITION"
  mv "$temporary" "$IMAGE"
fi

sha256sum "$IMAGE" > "$IMAGE.sha256"

CONTAINER_ARGS=(
  --containall
  --cleanenv
  --env HOME=/tmp
  --env XDG_CACHE_HOME=/cache
  --bind "$CACHE_DIR:/cache"
  --bind "$DATA_DIR:/work"
  --bind "$PROCESSOR:/opt/process_mbpp_plus_evalplus.py:ro"
)

apptainer exec "${CONTAINER_ARGS[@]}" "$IMAGE" \
  python /opt/process_mbpp_plus_evalplus.py export-manifest \
  --output /work/evalplus-manifest.jsonl \
  --provenance /work/source.json

apptainer exec "${CONTAINER_ARGS[@]}" "$IMAGE" \
  python /opt/process_mbpp_plus_evalplus.py prime-cache

python "$RENDERER" \
  --manifest "$DATA_DIR/evalplus-manifest.jsonl" \
  --output "$DATA_DIR/mbpp-plus-eval.jsonl" \
  --tokenizer "$TOKENIZER"

rows="$(wc -l < "$DATA_DIR/mbpp-plus-eval.jsonl")"
[[ "$rows" == "378" ]] || { echo "ERROR: expected 378 rows, found $rows" >&2; exit 1; }
echo "MBPP+ preparation complete: rows=$rows image=$IMAGE"
