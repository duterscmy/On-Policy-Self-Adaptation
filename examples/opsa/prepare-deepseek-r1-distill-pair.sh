#!/usr/bin/env bash
set -euo pipefail

# Run only on an aarch64 GH200 compute node. Downloads the student/teacher,
# proves sampled-token compatibility, and converts both checkpoints to the
# reshardable Megatron torch_dist format.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B}"
export STUDENT_MCORE="${STUDENT_MCORE:-${STUDENT_HF}_torch_dist}"
export TEACHER_MCORE="${TEACHER_MCORE:-${TEACHER_HF}_torch_dist}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-pair}"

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

echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"
nvidia-smi -L
python -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())'

hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir "$STUDENT_HF"
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --local-dir "$TEACHER_HF"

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
student_cfg_raw = json.loads((student_path / "config.json").read_text())
teacher_cfg_raw = json.loads((teacher_path / "config.json").read_text())

student_vocab = student.get_vocab()
teacher_vocab = teacher.get_vocab()

def vocab_digest(vocab):
    payload = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()

def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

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

chat_messages = [{"role": "user", "content": probes[0]}]
student_chat = token_ids(student.apply_chat_template(chat_messages, tokenize=True, add_generation_prompt=True))
teacher_chat = token_ids(teacher.apply_chat_template(chat_messages, tokenize=True, add_generation_prompt=True))

student_tokenizer_json = student_path / "tokenizer.json"
teacher_tokenizer_json = teacher_path / "tokenizer.json"
report = {
    "student": str(student_path),
    "teacher": str(teacher_path),
    "student_config": {
        "model_type": student_cfg.model_type,
        "architectures": getattr(student_cfg, "architectures", None),
        "vocab_size": student_cfg.vocab_size,
        "hidden_size": student_cfg.hidden_size,
        "num_hidden_layers": student_cfg.num_hidden_layers,
        "num_attention_heads": student_cfg.num_attention_heads,
        "num_key_value_heads": student_cfg.num_key_value_heads,
        "intermediate_size": student_cfg.intermediate_size,
        "rope_theta": student_cfg_raw.get("rope_theta"),
        "tie_word_embeddings": student_cfg.tie_word_embeddings,
    },
    "teacher_config": {
        "model_type": teacher_cfg.model_type,
        "architectures": getattr(teacher_cfg, "architectures", None),
        "vocab_size": teacher_cfg.vocab_size,
        "hidden_size": teacher_cfg.hidden_size,
        "num_hidden_layers": teacher_cfg.num_hidden_layers,
        "num_attention_heads": teacher_cfg.num_attention_heads,
        "num_key_value_heads": teacher_cfg.num_key_value_heads,
        "intermediate_size": teacher_cfg.intermediate_size,
        "rope_theta": teacher_cfg_raw.get("rope_theta"),
        "tie_word_embeddings": teacher_cfg.tie_word_embeddings,
    },
    "student_tokenizer_length": len(student),
    "teacher_tokenizer_length": len(teacher),
    "student_vocab_digest": vocab_digest(student_vocab),
    "teacher_vocab_digest": vocab_digest(teacher_vocab),
    "student_tokenizer_json_digest": file_digest(student_tokenizer_json),
    "teacher_tokenizer_json_digest": file_digest(teacher_tokenizer_json),
    "checks": checks,
    "probe_checks": probe_checks,
    "chat_template_token_ids_equal": student_chat == teacher_chat,
    "student_chat_token_ids": student_chat,
    "teacher_chat_token_ids": teacher_chat,
}

report_path = report_dir / "tokenizer_compatibility.json"
report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({
    "student_config": report["student_config"],
    "teacher_config": report["teacher_config"],
    "checks": checks,
    "all_probe_ids_equal": all(item["equal"] for item in probe_checks),
    "chat_template_token_ids_equal": report["chat_template_token_ids_equal"],
    "report": str(report_path),
}, indent=2, ensure_ascii=False))

required = list(checks.values()) + [item["equal"] for item in probe_checks]
if not all(required):
    raise SystemExit("Student and teacher tokenizers are not safe for sampled-token OPD")
if max(student_vocab.values()) >= teacher_cfg.vocab_size:
    raise SystemExit("Teacher embedding vocabulary cannot score every student token id")
PY_TOKENIZER_CHECK

convert_checkpoint() {
  local hf_path="$1"
  local final_path="$2"
  local model_script="$3"
  local stage_path="${final_path}.incomplete-${SLURM_JOB_ID:-manual}"

  if [[ -f "$final_path/latest_checkpointed_iteration.txt" && -d "$final_path/release" ]]; then
    echo "Conversion already complete: $final_path"
    return
  fi
  if [[ -e "$final_path" ]]; then
    echo "ERROR: refusing to overwrite incomplete destination $final_path" >&2
    return 1
  fi
  if [[ -e "$stage_path" ]]; then
    echo "ERROR: stale staging destination exists: $stage_path" >&2
    return 1
  fi

  cd "$SLIME_DIR"
  # shellcheck source=/dev/null
  source "$model_script"
  python tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$hf_path" \
    --save "$stage_path"
  [[ -f "$stage_path/latest_checkpointed_iteration.txt" && -d "$stage_path/release" ]] || {
    echo "ERROR: conversion did not produce a complete torch_dist checkpoint: $stage_path" >&2
    return 1
  }
  mv "$stage_path" "$final_path"
  echo "Conversion complete: $final_path"
}

convert_checkpoint "$STUDENT_HF" "$STUDENT_MCORE" scripts/models/deepseek-r1-distill-qwen-1.5B.sh
convert_checkpoint "$TEACHER_HF" "$TEACHER_MCORE" scripts/models/deepseek-r1-distill-qwen-7B.sh

echo "PREPARATION COMPLETE"
echo "student HF:      $STUDENT_HF"
echo "student MCore:   $STUDENT_MCORE"
echo "teacher HF:      $TEACHER_HF"
echo "teacher MCore:   $TEACHER_MCORE"
echo "tokenizer report: $REPORT_DIR/tokenizer_compatibility.json"
