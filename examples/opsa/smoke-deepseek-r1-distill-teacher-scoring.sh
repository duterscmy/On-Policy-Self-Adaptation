#!/usr/bin/env bash
set -euo pipefail

# Start the 7B teacher under the intended low-memory settings and verify the
# exact production /generate log-probability response for student token IDs.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
export SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
export SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
export MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
export STUDENT_HF="${STUDENT_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-1.5B}"
export TEACHER_HF="${TEACHER_HF:-$OPSA_ROOT/models/DeepSeek-R1-Distill-Qwen-7B}"
export REPORT_DIR="${REPORT_DIR:-$OPSA_ROOT/results/deepseek-r1-distill-pair}"

export CUDA_HOME="${CUDA_HOME:-/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
export NCCL_HOME="/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1"
export GCC14_LIB="/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64"
export TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

PORT="${PORT:-$((30000 + ${SLURM_JOB_ID:-1} % 10000))}"
URL="http://127.0.0.1:$PORT"
export URL
TEACHER_LOG_TAG="${TEACHER_LOG_TAG:-deepseek-r1-7b}"
SERVER_LOG="${SERVER_LOG:-$OPSA_ROOT/logs/${TEACHER_LOG_TAG}-teacher-scoring-${SLURM_JOB_ID:-manual}.log}"
mkdir -p "$OPSA_ROOT/logs" "$REPORT_DIR"

for path in "$STUDENT_HF/config.json" "$TEACHER_HF/config.json"; do
  [[ -f "$path" ]] || { echo "ERROR: missing $path" >&2; exit 1; }
done

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

echo "host/job: $(hostname) / ${SLURM_JOB_ID:-manual}"
nvidia-smi -L
CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path "$TEACHER_HF" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp 1 \
  --chunked-prefill-size 2048 \
  --mem-fraction-static 0.25 \
  --attention-backend triton \
  --disable-cuda-graph \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

waited=0
until curl -fsS --max-time 2 "$URL/health_generate" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: teacher exited during startup" >&2
    tail -n 100 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if (( waited >= 900 )); then
    echo "ERROR: teacher did not become healthy within 900 seconds" >&2
    tail -n 100 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  sleep 5
  waited=$((waited + 5))
done

python - <<'PY_SCORE_CHECK'
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

student = AutoTokenizer.from_pretrained(os.environ["STUDENT_HF"], use_fast=True, trust_remote_code=True)
teacher = AutoTokenizer.from_pretrained(os.environ["TEACHER_HF"], use_fast=True, trust_remote_code=True)
messages = [{"role": "user", "content": "Solve 2+3. Put the final answer in \\boxed{}."}]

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

prompt_ids = token_ids(student.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
response_ids = student.encode("We need compute 2+3=5. Therefore \\boxed{5}.", add_special_tokens=False)
tokens = prompt_ids + response_ids

if student.get_vocab() != teacher.get_vocab():
    raise SystemExit("tokenizer vocabularies differ before teacher scoring")

payload = {
    "input_ids": tokens,
    "sampling_params": {
        "temperature": 0,
        "max_new_tokens": 0,
        "skip_special_tokens": False,
    },
    "return_logprob": True,
    "logprob_start_len": 0,
}
request = Request(
    os.environ["URL"] + "/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request, timeout=300) as response:
    result = json.load(response)

entries = result.get("meta_info", {}).get("input_token_logprobs")
if not isinstance(entries, list) or len(entries) != len(tokens):
    raise SystemExit(f"bad logprob length: expected {len(tokens)}, got {None if entries is None else len(entries)}")
for position, (entry, expected_id) in enumerate(zip(entries, tokens, strict=True)):
    if not isinstance(entry, list) or len(entry) < 2:
        raise SystemExit(f"malformed logprob entry at {position}: {entry!r}")
    logprob, returned_id = entry[:2]
    if returned_id != expected_id:
        raise SystemExit(f"token mismatch at {position}: expected {expected_id}, got {returned_id}")
    # SGLang may return null for the first input token because it has no
    # preceding context. Every response-token score must still be finite.
    if position >= len(prompt_ids):
        if not isinstance(logprob, (int, float)) or not math.isfinite(logprob):
            raise SystemExit(f"non-finite response logprob at {position}: {logprob!r}")

response_logprobs = [float(entry[0]) for entry in entries[-len(response_ids):]]
report = {
    "student": os.environ["STUDENT_HF"],
    "teacher": os.environ["TEACHER_HF"],
    "server_url": os.environ["URL"],
    "teacher_cuda_graph_disabled": True,
    "teacher_mem_fraction_static": 0.25,
    "prompt_tokens": len(prompt_ids),
    "response_tokens": len(response_ids),
    "all_returned_token_ids_match": True,
    "all_logprobs_finite": True,
    "response_logprob_min": min(response_logprobs),
    "response_logprob_max": max(response_logprobs),
    "response_logprob_mean": sum(response_logprobs) / len(response_logprobs),
}
report_path = Path(os.environ["REPORT_DIR"]) / "teacher_scoring_smoke.json"
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
print(f"TEACHER SCORING SMOKE PASSED: {report_path}")
PY_SCORE_CHECK
