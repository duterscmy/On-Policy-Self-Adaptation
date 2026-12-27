#!/usr/bin/env bash
set -euo pipefail

# Upload results/ to a private Hugging Face dataset repo and verify file sizes.
# Does not delete anything locally.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
cd "$OPSA_ROOT/slime-upstream"
python scripts/upload_results_to_hf.py --results-root "$OPSA_ROOT/results"
