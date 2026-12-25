#!/usr/bin/env bash
set -euo pipefail

# Run only on an aarch64 GH200 compute node. Download the JustRL teacher and
# prove that it can score every token emitted by the DeepSeek-R1-Distill
# student. The teacher is served directly from Hugging Face format, so no
# Megatron conversion is needed.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/JustRL-DeepSeek-1.5B}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-justrl-teacher}"

mkdir -p "$OPSA_ROOT/models" "$OPSA_ROOT/logs" "$REPORT_DIR"
[[ -f "$STUDENT_HF/config.json" ]] || {
  echo "ERROR: missing existing student checkpoint: $STUDENT_HF" >&2
  exit 1
}

echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"
nvidia-smi -L
hf download hbx/JustRL-DeepSeek-1.5B --local-dir "$TEACHER_HF"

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


def vocab_digest(vocab):
    payload = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def token_ids(value):
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError(f"expected one tokenized sequence, got {len(value)}")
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
student_chat = token_ids(student.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
teacher_chat = token_ids(teacher.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

config_fields = [
    "model_type",
    "architectures",
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "max_position_embeddings",
    "rope_theta",
    "tie_word_embeddings",
]


def config_summary(config):
    return {field: getattr(config, field, None) for field in config_fields}


report = {
    "student": str(student_path),
    "teacher": str(teacher_path),
    "teacher_hf_repo": "hbx/JustRL-DeepSeek-1.5B",
    "student_config": config_summary(student_cfg),
    "teacher_config": config_summary(teacher_cfg),
    "student_tokenizer_length": len(student),
    "teacher_tokenizer_length": len(teacher),
    "student_vocab_digest": vocab_digest(student_vocab),
    "teacher_vocab_digest": vocab_digest(teacher_vocab),
    "checks": checks,
    "probe_checks": probe_checks,
    "chat_template_token_ids_equal": student_chat == teacher_chat,
    "student_chat_token_ids": student_chat,
    "teacher_chat_token_ids": teacher_chat,
}
report_path = report_dir / "tokenizer_compatibility.json"
report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

summary = {
    "student_config": report["student_config"],
    "teacher_config": report["teacher_config"],
    "checks": checks,
    "all_probe_ids_equal": all(item["equal"] for item in probe_checks),
    "chat_template_token_ids_equal": report["chat_template_token_ids_equal"],
    "report": str(report_path),
}
print(json.dumps(summary, indent=2, ensure_ascii=False))

required = list(checks.values()) + [item["equal"] for item in probe_checks]
if not all(required):
    raise SystemExit("Student and JustRL teacher tokenizers are not safe for sampled-token OPD")
if max(student_vocab.values()) >= teacher_cfg.vocab_size:
    raise SystemExit("JustRL teacher embedding vocabulary cannot score every student token id")
PY_TOKENIZER_CHECK

echo "JUSTRL TEACHER PREPARATION COMPLETE"
echo "student HF:       $STUDENT_HF"
echo "teacher HF:       $TEACHER_HF"
echo "tokenizer report: $REPORT_DIR/tokenizer_compatibility.json"
