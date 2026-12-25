#!/usr/bin/env bash
set -euo pipefail

# Download Skywork-OR1-Math-7B and verify exact sampled-token compatibility
# with the DeepSeek-R1-Distill-Qwen-1.5B student. Run on a compute node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Skywork-OR1-Math-7B}"
export TEACHER_REPO="${TEACHER_REPO:-Skywork/Skywork-OR1-Math-7B}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OPSA_ROOT/models" "$REPORT_DIR"
if [[ ! -f "$TEACHER_HF/config.json" ]]; then
  hf download "$TEACHER_REPO" --local-dir "$TEACHER_HF"
fi

[[ -f "$STUDENT_HF/config.json" ]] || { echo "ERROR: missing student: $STUDENT_HF" >&2; exit 1; }
[[ -f "$TEACHER_HF/config.json" ]] || { echo "ERROR: missing teacher: $TEACHER_HF" >&2; exit 1; }

python3 - <<'PY_COMPAT'
import json
import os
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

student_path = os.environ["STUDENT_HF"]
teacher_path = os.environ["TEACHER_HF"]
student = AutoTokenizer.from_pretrained(student_path, use_fast=True, trust_remote_code=True)
teacher = AutoTokenizer.from_pretrained(teacher_path, use_fast=True, trust_remote_code=True)
student_config = AutoConfig.from_pretrained(student_path, trust_remote_code=True)
teacher_config = AutoConfig.from_pretrained(teacher_path, trust_remote_code=True)

student_vocab = student.get_vocab()
teacher_vocab = teacher.get_vocab()
vocab_equal = student_vocab == teacher_vocab
special_fields = ["bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"]
special_ids = {
    field: {
        "student": getattr(student, field, None),
        "teacher": getattr(teacher, field, None),
        "equal": getattr(student, field, None) == getattr(teacher, field, None),
    }
    for field in special_fields
}
probe_texts = [
    "Solve 2+3 and put the answer in \\boxed{}.",
    "We need reason carefully. Therefore \\boxed{5}.",
    "<｜begin▁of▁sentence｜><｜User｜>test<｜Assistant｜>",
]
probe_equal = all(
    student.encode(text, add_special_tokens=False) == teacher.encode(text, add_special_tokens=False)
    for text in probe_texts
)

report = {
    "student": student_path,
    "teacher": teacher_path,
    "student_model_type": getattr(student_config, "model_type", None),
    "teacher_model_type": getattr(teacher_config, "model_type", None),
    "student_tokenizer_length": len(student),
    "teacher_tokenizer_length": len(teacher),
    "student_vocab_size": len(student_vocab),
    "teacher_vocab_size": len(teacher_vocab),
    "vocab_exactly_equal": vocab_equal,
    "special_token_ids": special_ids,
    "probe_encodings_equal": probe_equal,
    "student_chat_template_present": bool(student.chat_template),
    "teacher_chat_template_present": bool(teacher.chat_template),
}
report_path = Path(os.environ["REPORT_DIR"]) / "tokenizer_compatibility.json"
report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))

if not vocab_equal:
    raise SystemExit("ERROR: student and teacher vocabularies are not exactly equal")
if not all(item["equal"] for item in special_ids.values()):
    raise SystemExit("ERROR: student and teacher special-token IDs differ")
if not probe_equal:
    raise SystemExit("ERROR: student and teacher probe tokenizations differ")
print(f"SKYWORK TOKENIZER COMPATIBILITY PASSED: {report_path}")
PY_COMPAT

