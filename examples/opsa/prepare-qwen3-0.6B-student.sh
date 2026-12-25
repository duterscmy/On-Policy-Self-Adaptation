#!/usr/bin/env bash
set -euo pipefail

# Download Qwen3-0.6B, verify sampled-token compatibility with the existing
# Qwen3-4B-Instruct-2507 teacher, and convert the student to torch_dist.
# Run only on an aarch64 GH200 compute node.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/Qwen3-0.6B}"
export STUDENT_MCORE="${STUDENT_MCORE:-${STUDENT_HF}_torch_dist}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/Qwen3-4B-Instruct-2507}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/qwen3-0.6b-vs-qwen3-4b}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:${PYTHONPATH:-}"

mkdir -p "$OPSA_ROOT/models" "$OPSA_ROOT/logs" "$REPORT_DIR"
[[ -d "$TEACHER_HF" ]] || { echo "ERROR: missing teacher $TEACHER_HF" >&2; exit 1; }

echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"
nvidia-smi -L
hf download Qwen/Qwen3-0.6B --local-dir "$STUDENT_HF"

python3 - <<'PY_TOKENIZER_CHECK'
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

def digest(vocab):
    payload = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()

student_vocab = student.get_vocab()
teacher_vocab = teacher.get_vocab()
checks = {
    "vocab_mapping_equal": student_vocab == teacher_vocab,
    "tokenizer_length_equal": len(student) == len(teacher),
    "added_vocab_equal": student.get_added_vocab() == teacher.get_added_vocab(),
    "all_special_ids_equal": student.all_special_ids == teacher.all_special_ids,
    "eos_token_id_equal": student.eos_token_id == teacher.eos_token_id,
    "pad_token_id_equal": student.pad_token_id == teacher.pad_token_id,
}
probe_texts = [
    "Solve 2+3 and put the final answer in \\boxed{}.",
    "Let $x^2=9$. Find all real values of $x$.",
    "计算 $17\\times 19$。",
]
probe_ids_equal = [
    student.encode(text, add_special_tokens=False) == teacher.encode(text, add_special_tokens=False)
    for text in probe_texts
]
report = {
    "student": str(student_path),
    "teacher": str(teacher_path),
    "student_config": {
        "model_type": student_cfg.model_type,
        "hidden_size": student_cfg.hidden_size,
        "num_hidden_layers": student_cfg.num_hidden_layers,
        "num_attention_heads": student_cfg.num_attention_heads,
        "num_key_value_heads": student_cfg.num_key_value_heads,
        "vocab_size": student_cfg.vocab_size,
    },
    "teacher_config": {
        "model_type": teacher_cfg.model_type,
        "hidden_size": teacher_cfg.hidden_size,
        "num_hidden_layers": teacher_cfg.num_hidden_layers,
        "num_attention_heads": teacher_cfg.num_attention_heads,
        "num_key_value_heads": teacher_cfg.num_key_value_heads,
        "vocab_size": teacher_cfg.vocab_size,
    },
    "student_vocab_digest": digest(student_vocab),
    "teacher_vocab_digest": digest(teacher_vocab),
    "checks": checks,
    "probe_token_ids_equal": probe_ids_equal,
    "note": "Chat templates need not match: the teacher scores the student's exact sampled token IDs.",
}
path = report_dir / "tokenizer_compatibility.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(report, indent=2, ensure_ascii=False))
if not all(checks.values()) or not all(probe_ids_equal):
    raise SystemExit("Qwen3-0.6B and Qwen3-4B token IDs are not safe for OPD scoring")
PY_TOKENIZER_CHECK

if [[ -f "$STUDENT_MCORE/latest_checkpointed_iteration.txt" && -d "$STUDENT_MCORE/release" ]]; then
  echo "Conversion already complete: $STUDENT_MCORE"
else
  [[ ! -e "$STUDENT_MCORE" ]] || { echo "ERROR: refusing to overwrite incomplete $STUDENT_MCORE" >&2; exit 1; }
  stage_path="${STUDENT_MCORE}.incomplete-${SLURM_JOB_ID:-manual}"
  [[ ! -e "$stage_path" ]] || { echo "ERROR: stale staging path $stage_path" >&2; exit 1; }
  cd "$SLIME_DIR"
  source scripts/models/qwen3-0.6B.sh
  python3 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$STUDENT_HF" \
    --save "$stage_path"
  [[ -f "$stage_path/latest_checkpointed_iteration.txt" && -d "$stage_path/release" ]] || {
    echo "ERROR: conversion incomplete: $stage_path" >&2
    exit 1
  }
  mv "$stage_path" "$STUDENT_MCORE"
fi

echo "QWEN3-0.6B PREPARATION COMPLETE"
echo "student HF:    $STUDENT_HF"
echo "student MCore: $STUDENT_MCORE"
echo "report:        $REPORT_DIR/tokenizer_compatibility.json"
