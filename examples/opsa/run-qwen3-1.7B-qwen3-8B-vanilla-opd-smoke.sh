#!/usr/bin/env bash
set -euo pipefail

# Four-GPU, one-step Vanilla OPD smoke for:
#   Qwen3-1.7B student -> Qwen3-8B teacher
#
# Run only on an aarch64 GH200 compute node.  The teacher stays in Hugging Face
# format and shares one rollout GPU.  The student checkpoint is written only to
# node-local temporary storage because this is a smoke test.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/Qwen3-1.7B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Qwen3-8B}"
export TEACHER_HF_REPO="${TEACHER_HF_REPO:-Qwen/Qwen3-8B}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-qwen3-8b}"

mkdir -p "$OPSA_ROOT/models" "$OPSA_ROOT/logs" "$REPORT_DIR"
[[ -f "$STUDENT_HF/config.json" ]] || {
  echo "ERROR: missing student checkpoint: $STUDENT_HF" >&2
  exit 1
}

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 35 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 35 GiB before downloading Qwen3-8B" >&2
  exit 1
fi

echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"
nvidia-smi -L

if [[ ! -f "$TEACHER_HF/config.json" ]]; then
  echo "Downloading $TEACHER_HF_REPO to $TEACHER_HF"
  hf download "$TEACHER_HF_REPO" --local-dir "$TEACHER_HF"
fi

python - <<'PY_TOKENIZER_CHECK'
import hashlib
import json
import os
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

student_path = Path(os.environ["STUDENT_HF"])
teacher_path = Path(os.environ["TEACHER_HF"])
report_dir = Path(os.environ["REPORT_DIR"])

student = AutoTokenizer.from_pretrained(student_path, use_fast=True, trust_remote_code=True)
teacher = AutoTokenizer.from_pretrained(teacher_path, use_fast=True, trust_remote_code=True)
student_cfg = AutoConfig.from_pretrained(student_path, trust_remote_code=True)
teacher_cfg = AutoConfig.from_pretrained(teacher_path, trust_remote_code=True)
student_vocab = student.get_vocab()
teacher_vocab = teacher.get_vocab()


def digest(vocab):
    payload = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def ids(value):
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError(f"expected one sequence, got {len(value)}")
        value = value[0]
    return list(value)


checks = {
    "vocab_mapping_equal": student_vocab == teacher_vocab,
    "tokenizer_length_equal": len(student) == len(teacher),
    "added_vocab_equal": student.get_added_vocab() == teacher.get_added_vocab(),
    "special_tokens_map_equal": student.special_tokens_map == teacher.special_tokens_map,
    "all_special_ids_equal": student.all_special_ids == teacher.all_special_ids,
    "bos_token_id_equal": student.bos_token_id == teacher.bos_token_id,
    "eos_token_id_equal": student.eos_token_id == teacher.eos_token_id,
    "pad_token_id_equal": student.pad_token_id == teacher.pad_token_id,
    "model_type_equal": student_cfg.model_type == teacher_cfg.model_type,
    "vocab_size_equal": student_cfg.vocab_size == teacher_cfg.vocab_size,
}

probes = [
    "Solve 2+3 and put the final answer in \\boxed{}.",
    "Let $x^2=9$. Find all real values of $x$.",
    "计算 $17\\times 19$。",
    "<think>Check the arithmetic carefully.</think>\\boxed{5}",
]
probe_checks = []
for text in probes:
    student_ids = student.encode(text, add_special_tokens=False)
    teacher_ids = teacher.encode(text, add_special_tokens=False)
    probe_checks.append({
        "text": text,
        "equal": student_ids == teacher_ids,
        "student_ids": student_ids,
        "teacher_ids": teacher_ids,
    })

messages = [{"role": "user", "content": probes[0]}]
student_chat = ids(student.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
))
teacher_chat = ids(teacher.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
))

report = {
    "student": str(student_path),
    "teacher": str(teacher_path),
    "teacher_hf_repo": os.environ["TEACHER_HF_REPO"],
    "student_model_type": student_cfg.model_type,
    "teacher_model_type": teacher_cfg.model_type,
    "student_vocab_size": student_cfg.vocab_size,
    "teacher_vocab_size": teacher_cfg.vocab_size,
    "student_tokenizer_length": len(student),
    "teacher_tokenizer_length": len(teacher),
    "student_vocab_digest": digest(student_vocab),
    "teacher_vocab_digest": digest(teacher_vocab),
    "checks": checks,
    "probe_checks": probe_checks,
    "no_thinking_chat_template_token_ids_equal": student_chat == teacher_chat,
    "student_chat_token_ids": student_chat,
    "teacher_chat_token_ids": teacher_chat,
}
report_path = report_dir / "tokenizer_compatibility.json"
report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({
    "checks": checks,
    "all_probe_ids_equal": all(item["equal"] for item in probe_checks),
    "no_thinking_chat_template_token_ids_equal": report["no_thinking_chat_template_token_ids_equal"],
    "report": str(report_path),
}, indent=2, ensure_ascii=False))

required = list(checks.values())
required.extend(item["equal"] for item in probe_checks)
required.append(report["no_thinking_chat_template_token_ids_equal"])
if not all(required):
    raise SystemExit("Qwen3-1.7B and Qwen3-8B tokenizers are not safe for sampled-token OPD")
if max(student_vocab.values()) >= teacher_cfg.vocab_size:
    raise SystemExit("teacher embedding vocabulary cannot score every student token id")
PY_TOKENIZER_CHECK

export HF_CKPT="$STUDENT_HF"
export MCORE_CKPT="$OPSA_ROOT/models/Qwen3-1.7B_torch_dist"
export OPD_TEACHER_MODEL="$TEACHER_HF"
export METHOD=opd
export OPD_LOSS_TYPE=vanilla
export OPD_TOKEN_FILTER=all
export OPD_DIAGNOSTICS_INTERVAL=1
export RUN_NAME="qwen3-1.7b-qwen3-8b-vanilla-opd-smoke-${SLURM_JOB_ID:-manual}"
export SAVE_DIR="${SLURM_TMPDIR:-/tmp}/$RUN_NAME"
export LOG_FILE="$OPSA_ROOT/logs/$RUN_NAME.log"
export PROMPT_DATA="$OPSA_ROOT/data/dapo-math-17k/smoke-8.jsonl"

export ACTOR_GPUS=2
export ROLLOUT_GPUS=2
export TP_SIZE=1
export ROLLOUT_GPUS_PER_ENGINE=1
export NUM_ROLLOUT=1
export ROLLOUT_BATCH_SIZE=2
export N_SAMPLES=1
export GLOBAL_BATCH_SIZE=2
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-4096}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
export RUN_EVAL=0
export SAVE_INTERVAL=1
export RETAIN_BEST_AND_LAST=0
export DISABLE_THINKING=1

export ROLLOUT_MEM_FRACTION="${ROLLOUT_MEM_FRACTION:-0.25}"
export OPD_TEACHER_GPU_SLOT=2
export OPD_TEACHER_TP=1
export OPD_TEACHER_MEM_FRACTION="${OPD_TEACHER_MEM_FRACTION:-0.25}"
export OPD_TEACHER_CHUNKED_PREFILL_SIZE=2048
export OPD_TEACHER_DISABLE_CUDA_GRAPH=1
export OPD_TEACHER_START_TIMEOUT=1200
export OPD_TEACHER_LOG="$OPSA_ROOT/logs/qwen3-8b-teacher-e2e-${SLURM_JOB_ID:-manual}.log"

exec bash "$SLIME_DIR/examples/opsa/run-qwen3-1.7B-opd-opsa-study.sh"
