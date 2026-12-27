#!/usr/bin/env bash
set -euo pipefail

# Upload the retained non-main-setting OPD checkpoints to private Hugging Face
# repos and verify sizes and checksums. Does not delete anything locally.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"

curl -sI -m 20 https://huggingface.co | head -1 || { echo "NO NETWORK ACCESS TO HUGGING FACE FROM THIS NODE"; exit 3; }
cd "$SLIME_DIR"
python scripts/upload_checkpoints_to_hf.py \
  --outputs-root "$OPSA_ROOT/outputs" \
  --group "${GROUP:-other-settings}" \
  --manifest "$SLIME_DIR/experiment_log/hf_checkpoint_manifest_${GROUP:-other-settings}.json"
