#!/usr/bin/env bash
set -euo pipefail

# Download Qwen3-4B-Thinking-2507 and verify that it can score every token
# emitted by the Qwen3-1.7B thinking-mode student. Run on a GH200 compute node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/Qwen3-1.7B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Qwen3-4B-Thinking-2507}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/qwen3-1.7b-qwen3-4b-thinking-2507}"

mkdir -p "$OPSA_ROOT/models" "$REPORT_DIR"
[[ -f "$STUDENT_HF/config.json" ]] || { echo "ERROR: missing student $STUDENT_HF" >&2; exit 1; }

available_gib="$(df -Pk "$OPSA_ROOT" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')"
if (( available_gib < 15 )); then
  echo "ERROR: only ${available_gib} GiB free; require at least 15 GiB" >&2
  exit 1
fi

if [[ ! -f "$TEACHER_HF/config.json" ]]; then
  echo "Downloading Qwen/Qwen3-4B-Thinking-2507 to $TEACHER_HF"
  hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir "$TEACHER_HF"
fi

python3 - <<'PY'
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

def template_ids(tokenizer):
    value = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Solve 2+3 carefully."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)

probes = [
    "Solve 2+3 carefully.",
    "计算 $17\\times19$，并给出推理过程。",
    "<think>Check the arithmetic.</think>\\boxed{5}",
]
probe_checks = []
for text in probes:
    s_ids = student.encode(text, add_special_tokens=False)
    t_ids = teacher.encode(text, add_special_tokens=False)
    probe_checks.append({"text": text, "equal": s_ids == t_ids})

s_chat = template_ids(student)
t_chat = template_ids(teacher)
checks = {
    "vocab_mapping_equal": student_vocab == teacher_vocab,
    "tokenizer_length_equal": len(student) == len(teacher),
    "added_vocab_equal": student.get_added_vocab() == teacher.get_added_vocab(),
    "all_special_ids_equal": student.all_special_ids == teacher.all_special_ids,
    "eos_token_id_equal": student.eos_token_id == teacher.eos_token_id,
    "pad_token_id_equal": student.pad_token_id == teacher.pad_token_id,
    "vocab_size_equal": student_cfg.vocab_size == teacher_cfg.vocab_size,
    "thinking_chat_template_ids_equal": s_chat == t_chat,
}
report = {
    "student": str(student_path),
    "teacher": str(teacher_path),
    "teacher_hf_repo": "Qwen/Qwen3-4B-Thinking-2507",
    "student_vocab_digest": digest(student_vocab),
    "teacher_vocab_digest": digest(teacher_vocab),
    "student_special_ids": student.all_special_ids,
    "teacher_special_ids": teacher.all_special_ids,
    "checks": checks,
    "probe_checks": probe_checks,
    "student_thinking_template_ids": s_chat,
    "teacher_thinking_template_ids": t_chat,
}
path = report_dir / "tokenizer_compatibility.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"checks": checks, "probe_checks": probe_checks, "report": str(path)}, indent=2))

required = list(checks.values()) + [item["equal"] for item in probe_checks]
if not all(required):
    raise SystemExit("student/teacher token IDs or thinking templates are incompatible for sampled-token OPD")
if max(student_vocab.values()) >= teacher_cfg.vocab_size:
    raise SystemExit("teacher cannot score every student token ID")
PY

echo "QWEN3-4B-THINKING-2507 PREPARATION COMPLETE: $TEACHER_HF"
