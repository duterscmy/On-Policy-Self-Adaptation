#!/usr/bin/env bash
set -euo pipefail

# Submit:
#  1) Qwen3-1.7B thinking -> Qwen3-4B-Thinking-2507 Vanilla OPD (200 updates),
#  2) the teacher's five-benchmark thinking-mode evaluation.

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

TRAIN_RUNNER="$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
CONVERT_RUNNER="$SLIME_DIR/examples/opsa/prepare-qwen3-8B-eval.sh"
EVAL_RUNNER="$SLIME_DIR/examples/opsa/eval-qwen3-1.7B-expanded-suite.sh"
STUDENT_HF="$OPSA_ROOT/models/Qwen3-1.7B"
STUDENT_MCORE="$OPSA_ROOT/models/Qwen3-1.7B_torch_dist"
TEACHER_HF="$OPSA_ROOT/models/Qwen3-4B-Thinking-2507"
TEACHER_MCORE="$OPSA_ROOT/models/Qwen3-4B-Thinking-2507_torch_dist"
QWEN4B_ARGS="$SLIME_DIR/scripts/models/qwen3-4B.sh"

RUN_NAME="qwen3-4b-thinking-opd-vanilla-200-s1234-avg32"
SAVE_DIR="$OPSA_ROOT/outputs/qwen3-1.7b-$RUN_NAME"

for script in "$TRAIN_RUNNER" "$CONVERT_RUNNER" "$EVAL_RUNNER"; do
  [[ -x "$script" ]] || { echo "ERROR: missing executable $script" >&2; exit 1; }
done
for file in "$STUDENT_HF/config.json" "$STUDENT_MCORE/latest_checkpointed_iteration.txt" "$TEACHER_HF/config.json" "$QWEN4B_ARGS"; do
  [[ -f "$file" ]] || { echo "ERROR: missing $file" >&2; exit 1; }
done
[[ ! -e "$SAVE_DIR" ]] || { echo "ERROR: refusing to overwrite or resume $SAVE_DIR" >&2; exit 1; }
mkdir -p "$OPSA_ROOT/logs" "$OPSA_ROOT/outputs"

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 65 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 65 GiB" >&2
  exit 1
fi

train_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  --job-name=q4bt-vanilla-200 --output="$OPSA_ROOT/logs/study-%x-%j.log" \
  --export="ALL,METHOD=opd,OPD_LOSS_TYPE=vanilla,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER_HF,RUN_NAME=$RUN_NAME,SAVE_DIR=$SAVE_DIR,ACTOR_GPUS=2,ROLLOUT_GPUS=2,NUM_ROLLOUT=200,ROLLOUT_BATCH_SIZE=64,N_SAMPLES=1,GLOBAL_BATCH_SIZE=64,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384,ROLLOUT_TEMPERATURE=0.6,ROLLOUT_TOP_P=0.95,ROLLOUT_TOP_K=20,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=20,EVAL_INTERVAL=20,SAVE_INTERVAL=20,N_SAMPLES_PER_EVAL_PROMPT=32,RUN_EVAL=1,RETAIN_BEST_AND_LAST=1,RETENTION_POLL_SECONDS=60,NO_SAVE_OPTIM=1,OPD_DIAGNOSTICS_INTERVAL=20,DISABLE_THINKING=0,ROLLOUT_MEM_FRACTION=0.25,OPD_TEACHER_MEM_FRACTION=0.25,OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048,OPD_TEACHER_DISABLE_CUDA_GRAPH=1,OPD_TEACHER_START_TIMEOUT=1200,LEARNING_RATE=1e-6,SEED=1234,ROLLOUT_SEED=42" \
  "$TRAIN_RUNNER")"

if [[ -f "$TEACHER_MCORE/latest_checkpointed_iteration.txt" && -d "$TEACHER_MCORE/release" ]]; then
  convert_job=""
  dependency_args=()
else
  convert_job="$(sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=02:00:00 \
    --job-name=q4bt-eval-convert --output="$OPSA_ROOT/logs/%x-%j.log" \
    --export="ALL,HF_CKPT=$TEACHER_HF,MCORE_CKPT=$TEACHER_MCORE,MODEL_ARGS_SCRIPT=$QWEN4B_ARGS,MODEL_ARGS_ROTARY_BASE=5000000" \
    "$CONVERT_RUNNER")"
  dependency_args=(--dependency="afterok:$convert_job")
fi

teacher_eval_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time="$TIME_LIMIT" \
  "${dependency_args[@]}" \
  --job-name=q4bt-five-eval --output="$OPSA_ROOT/logs/%x-%j.log" \
  --export="ALL,RUN_ID=qwen3-4b-thinking-2507-teacher,MODEL_KIND=base,HF_CKPT=$TEACHER_HF,MCORE_CKPT=$TEACHER_MCORE,MODEL_ARGS_SCRIPT=$QWEN4B_ARGS,MODEL_ARGS_ROTARY_BASE=5000000,DISABLE_THINKING=0,EVAL_MAX_RESPONSE_LEN=38912,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=20,ROLLOUT_SEED=42,ROLLOUT_MEM_FRACTION=0.65" \
  "$EVAL_RUNNER")"

printf 'training=%s save=%s\n' "$train_job" "$SAVE_DIR"
if [[ -n "$convert_job" ]]; then
  printf 'teacher_conversion=%s\n' "$convert_job"
else
  printf 'teacher_conversion=already-complete\n'
fi
printf 'teacher_five_benchmark_eval=%s\n' "$teacher_eval_job"
