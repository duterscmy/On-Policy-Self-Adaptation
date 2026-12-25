#!/usr/bin/env bash
# Early-stop a running OPD training job when its AIME24 Avg@8 stops improving.
# Login-node safe: shell + grep + Slurm commands only.
# Rule: after the eval at step >= MIN_STEP, stop once the best score has not
# improved for PATIENCE consecutive evals. Before cancelling, dependent eval
# jobs are switched from afterok to afterany so the best-checkpoint evaluation
# still runs.
# Usage: TRAIN_JOB=... TRAIN_LOG=... EVAL_JOBS="id id" early-stop-on-aime-plateau.sh
set -uo pipefail
: "${TRAIN_JOB:?}" "${TRAIN_LOG:?}"
EVAL_JOBS="${EVAL_JOBS:-}"
MIN_STEP="${MIN_STEP:-79}"
PATIENCE="${PATIENCE:-2}"
POLL="${POLL:-120}"
log() { echo "[$(date '+%F %T')] $*"; }
log "watching job=$TRAIN_JOB log=$TRAIN_LOG min_step=$MIN_STEP patience=$PATIENCE evals=$EVAL_JOBS"
seen=0
while true; do
  state="$(squeue -j "$TRAIN_JOB" -h -o %T 2>/dev/null)"
  if [[ -z "$state" ]]; then log "training job ended on its own; exiting"; exit 0; fi
  if [[ -f "$TRAIN_LOG" ]]; then
    mapfile -t rows < <(sed -n -E "s/.*eval ([0-9]+): \{'eval\/aime': ([0-9.]+).*/\1 \2/p" "$TRAIN_LOG")
    if (( ${#rows[@]} > seen )); then
      seen=${#rows[@]}
      best=-1; best_step=-1; since=0; last_step=-1
      for r in "${rows[@]}"; do
        read -r step score <<<"$r"
        if awk -v a="$score" -v b="$best" 'BEGIN{exit !(a>b)}'; then best=$score; best_step=$step; since=0; else since=$((since+1)); fi
        last_step=$step
      done
      log "eval step=$last_step score=${rows[-1]#* } best=$best@$best_step no_improve=$since"
      if (( last_step >= MIN_STEP && since >= PATIENCE )); then
        for j in $EVAL_JOBS; do
          scontrol update JobId="$j" Dependency="afterany:$TRAIN_JOB" && log "eval job $j -> afterany:$TRAIN_JOB"
        done
        # Let the checkpoint for this eval step finish writing.
        sleep 300
        scancel "$TRAIN_JOB" && log "EARLY STOP: cancelled $TRAIN_JOB at step $last_step (best $best @ step $best_step)"
        exit 0
      fi
    fi
  fi
  sleep "$POLL"
done
