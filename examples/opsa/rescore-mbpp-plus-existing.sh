#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
SCORER="$SLIME_DIR/examples/opsa/score-mbpp-plus-evalplus.sh"
PARALLEL="${EVALPLUS_PARALLEL:-32}"

(( $# > 0 )) || { echo "Usage: $0 RESULT_DIR [...]" >&2; exit 2; }

for result_dir in "$@"; do
  if [[ -f "$result_dir/summary.json" ]]; then
    echo "Skipping completed result: $result_dir"
    continue
  fi
  [[ -f "$result_dir/raw-samples.jsonl" ]] || {
    echo "ERROR: missing raw samples: $result_dir/raw-samples.jsonl" >&2
    exit 1
  }
  echo "Scoring existing samples: $result_dir"
  RESULT_DIR="$result_dir" EVALPLUS_PARALLEL="$PARALLEL" bash "$SCORER"
done
