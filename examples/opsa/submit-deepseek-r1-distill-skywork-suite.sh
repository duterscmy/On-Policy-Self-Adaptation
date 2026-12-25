#!/usr/bin/env bash
set -euo pipefail

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
ACCOUNT="${SLURM_ACCOUNT:-ehpc-reg-2026r01-278-gpu}"
PARTITION="${SLURM_PARTITION:-gpu}"
TEACHER_HF="$OPSA_ROOT/models/Skywork-OR1-Math-7B"
TEACHER_MCORE="$OPSA_ROOT/models/Skywork-OR1-Math-7B_torch_dist"
MODEL_ARGS="$SLIME_DIR/scripts/models/deepseek-r1-distill-qwen-7B.sh"
PREP="$SLIME_DIR/examples/opsa/prepare-skywork-or1-math-7b.sh"
CONVERT="$SLIME_DIR/examples/opsa/prepare-qwen3-8B-eval.sh"
SCORE_SMOKE="$SLIME_DIR/examples/opsa/smoke-deepseek-r1-distill-teacher-scoring.sh"
E2E_SMOKE="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-opd-smoke.sh"
EVAL="$SLIME_DIR/examples/opsa/eval-deepseek-r1-distill-best-checkpoint.sh"
TRAIN="$SLIME_DIR/examples/opsa/run-deepseek-r1-distill-skywork-opd-study.sh"

for script in "$PREP" "$CONVERT" "$SCORE_SMOKE" "$E2E_SMOKE" "$EVAL" "$TRAIN"; do
  [[ -x "$script" ]] || { echo "ERROR: script is not executable: $script" >&2; exit 1; }
done
mkdir -p "$OPSA_ROOT/logs"

prep_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=04:00:00 \
  --job-name=sky7-prep \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-prepare-%j.log" \
  "$PREP")"

convert_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=03:00:00 \
  --dependency="afterok:$prep_job" \
  --job-name=sky7-convert \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-convert-%j.log" \
  --export="ALL,HF_CKPT=$TEACHER_HF,MCORE_CKPT=$TEACHER_MCORE,MODEL_ARGS_SCRIPT=$MODEL_ARGS" \
  "$CONVERT")"

score_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:1 --time=01:00:00 \
  --dependency="afterok:$prep_job" \
  --job-name=sky7-score \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-score-smoke-%j.log" \
  --export="ALL,TEACHER_HF=$TEACHER_HF,REPORT_DIR=$OPSA_ROOT/results/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b,TEACHER_LOG_TAG=skywork-or1-math7b" \
  "$SCORE_SMOKE")"

e2e_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=02:00:00 \
  --dependency="afterok:$score_job" \
  --job-name=sky7-e2e \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-e2e-smoke-%j.log" \
  --export="ALL,OPD_TEACHER_MODEL=$TEACHER_HF,RUN_NAME=deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-smoke,MAX_RESPONSE_LEN=8192,MAX_TOKENS_PER_GPU=16384" \
  "$E2E_SMOKE")"

eval_dependency="afterok:$convert_job:$e2e_job"
teacher_base_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=08:00:00 \
  --dependency="$eval_dependency" \
  --job-name=sky7-base16 \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-base16-%j.log" \
  --export="ALL,RUN_ID=skywork-or1-math7b-thinking-base,BASE_MODEL=1,HF_CKPT=$TEACHER_HF,MCORE_CKPT=$TEACHER_MCORE,MODEL_ARGS_SCRIPT=$MODEL_ARGS,DISABLE_THINKING=0,EVAL_SUITE=base32,N_SAMPLES_PER_EVAL_PROMPT=16,EVAL_MAX_RESPONSE_LEN=32768,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=-1,ROLLOUT_SEED=42" \
  "$EVAL")"

teacher_math_job="$(sbatch --parsable \
  -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=04:00:00 \
  --dependency="$eval_dependency" \
  --job-name=sky7-math4 \
  --output="$OPSA_ROOT/logs/skywork-or1-math7b-math4-%j.log" \
  --export="ALL,RUN_ID=skywork-or1-math7b-thinking-base,BASE_MODEL=1,HF_CKPT=$TEACHER_HF,MCORE_CKPT=$TEACHER_MCORE,MODEL_ARGS_SCRIPT=$MODEL_ARGS,DISABLE_THINKING=0,EVAL_SUITE=math500,N_SAMPLES_PER_EVAL_PROMPT=4,EVAL_MAX_RESPONSE_LEN=32768,EVAL_TEMPERATURE=0.6,EVAL_TOP_P=0.95,EVAL_TOP_K=-1,ROLLOUT_SEED=42" \
  "$EVAL")"

train_dependency="afterok:$teacher_base_job:$teacher_math_job"
submit_train() {
  local short="$1"
  local loss="$2"
  local extra_exports="${3:-}"
  local run_name="deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-${short}-thinking-200-s1234-avg16"
  local exports="ALL,RUN_NAME=$run_name,OPD_LOSS_TYPE=$loss,OPD_TOKEN_FILTER=all,OPD_TEACHER_MODEL=$TEACHER_HF,NUM_ROLLOUT=200,MAX_RESPONSE_LEN=12000,N_SAMPLES_PER_EVAL_PROMPT=16,EVAL_INTERVAL=20,SAVE_INTERVAL=20,NO_SAVE_OPTIM=1"
  if [[ -n "$extra_exports" ]]; then
    exports+=",$extra_exports"
  fi
  sbatch --parsable \
    -A "$ACCOUNT" -p "$PARTITION" --nodes=1 --gres=gpu:4 --time=12:00:00 \
    --dependency="$train_dependency" \
    --job-name="sky7-${short}-200" \
    --output="$OPSA_ROOT/logs/skywork-${short}-200-%j.log" \
    --export="$exports" \
    "$TRAIN"
}

vanilla_job="$(submit_train vanilla vanilla)"
geometry_job="$(submit_train geometry geometry_corrected)"
bernoulli_job="$(submit_train bernoulli bernoulli OPD_BERNOULLI_CLIP=0.0)"
balanced_job="$(submit_train balanced balanced_bernoulli OPD_BALANCE_ALPHA=0.5,OPD_BALANCE_BINS=10,OPD_BALANCE_MAX_WEIGHT=5.0)"
sure_job="$(submit_train sure sure OPD_SURE_ALPHA=1.0)"
power_job="$(submit_train power-a5 power_opd OPD_POWER_ALPHA=5.0)"

printf 'prepare=%s\nconvert=%s\nteacher_scoring_smoke=%s\ne2e_smoke=%s\nteacher_base_avg16=%s\nteacher_math_avg4=%s\n' \
  "$prep_job" "$convert_job" "$score_job" "$e2e_job" "$teacher_base_job" "$teacher_math_job"
printf 'vanilla=%s\ngeometry=%s\nbernoulli=%s\nbalanced=%s\nsure=%s\npower_a5=%s\n' \
  "$vanilla_job" "$geometry_job" "$bernoulli_job" "$balanced_job" "$sure_job" "$power_job"
