# On-Policy Distillation Example

This example shows how to run **on-policy distillation (OPD)** using slime. A small student (Qwen3-8B) is aligned to imitate a larger teacher (Qwen3-32B) by training only on the student's own rollouts and matching the teacher's token-level log-probabilities.

## Key Features

- **OPD is orthogonal to advantage estimators**: OPD works as an additive KL penalty on top of any advantage estimator (GRPO, PPO, REINFORCE++, etc.), not as a separate estimator.
- **Two teacher modes**:
  - **sglang**: Teacher runs on an external SGLang server, teacher log-probs are obtained during rollout.
  - **megatron**: Teacher is loaded directly into Megatron via `--opd-teacher-load`, teacher log-probs are computed during training forward pass.

## Key Arguments

| Argument | Description |
|----------|-------------|
| `--use-opd` | Enable on-policy distillation. Required flag to use OPD. |
| `--opd-type` | Type of OPD: `sglang` or `megatron`. Required when `--use-opd` is set. |
| `--opd-kl-coef` | OPD KL penalty coefficient (default: 1.0). |
| `--opd-loss-type` | `vanilla`, `geometry_corrected`, `bernoulli`, `balanced_bernoulli`, detached-probability `weighted`, `power_log`, or `sure`. |
| `--opd-token-filter` | `all`, `high_conf`, or DP-local `bottom_percent`; filtering applies only to the OPD term. |
| `--opd-filter-normalization` | `selected` (historical default) averages over selected tokens; `valid` keeps the all-valid-token denominator and zeroes unselected losses for scale-controlled filtering experiments. |
| `--opd-high-conf-threshold` | Strict student-probability threshold for `high_conf` (default: 0.5). |
| `--opd-bottom-fraction` | Fraction of lowest-student-probability valid tokens for `bottom_percent` (default: 0.2). |
| `--opd-geometry-alpha` | Exponent in the detached weight `(1-pS)^(-alpha)` (default: 0.5). |
| `--opd-power-alpha` | Non-negative exponent for `power_log` (default: 0.5); `0` is GC-OPD and `1` is Bernoulli OPD. |
| `--opd-sure-alpha` | Non-negative SuRe surprise coefficient (default: 1.0); `0` recovers the paper's vanilla K2 objective. |
| `--opd-bernoulli-clip` | Optional absolute clip on the Bernoulli sampled-token gradient `pS-pT`; `0` disables it. |
| `--opd-balance-alpha` | Partial probability-bin gradient-mass correction for `balanced_bernoulli` (default: 0.5). |
| `--opd-balance-bins` | Number of equal-width student-probability bins (default: 10). |
| `--opd-balance-max-weight` | Symmetric per-token weight bound with valid-token mean fixed to one (default: 5). |
| `--opd-teacher-load` | Path to teacher checkpoint. **Required** when `--opd-type=megatron`, **must not be set** when `--opd-type=sglang`. |
| `--opd-teacher-ckpt-step` | Optional checkpoint step for teacher model. |

## Mode Comparison

| Mode | Teacher Location | When to use |
|------|------------------|-------------|
| `sglang` | External SGLang server | Teacher has different architecture or larger than GPU memory |
| `megatron` | Loaded into Megatron training | Teacher has same architecture as policy/ref model |

The default `vanilla + all` combination retains the legacy sampled reverse-KL
path. Non-default objectives separate the OPD term from the base reward
advantage, so confidence filtering does not remove ordinary task-reward
learning. `geometry_corrected` uses sampled-token log-odds, `bernoulli` uses
the teacher sampled-token probability as a binary target, and `weighted`
interpolates the sampled-token gradient geometry with `alpha`. The separate
`power_log` family uses the detached teacher signal
`(pT^alpha - pS^alpha) / alpha` with a sampled-token log-odds surrogate.
Its `alpha=0` limit exactly reuses `geometry_corrected`, its `alpha=1`
endpoint exactly reuses `bernoulli`, and values above one increasingly favor
disagreements in high-probability regions.

`sure` implements Surprise-aware Reweighting (SuRe; arXiv:2608.25643). It
multiplies the per-token K2 loss by the detached bounded weight
`1 + alpha * (1 - pS)`. The reducer keeps the ordinary valid-token count as
its denominator; it does not normalize by the sum or mean of the weights.
This is distinct from the local `weighted` objective: SuRe further amplifies
low-probability tokens, whereas `weighted` reduces the relative suppression of
high-probability tokens.

`balanced_bernoulli` starts from Bernoulli OPD and measures the total
`|pS-pT|` gradient mass in each student-probability bin within the current
training microbatch. Tokens in bin `b` receive a detached weight proportional
to `M_b^{-alpha}`. The weights have mean one over selected valid response
tokens and are shrunk toward one to respect the configured bound. Thus
`alpha=0` is exactly Bernoulli OPD, `alpha=0.5` is a partial correction, and
`alpha=1` targets equal total Bernoulli gradient mass per occupied bin before
bounding.

## Components

- `slime/rollout/on_policy_distillation.py` implements (for SGLang mode):
  - `reward_func` calls the teacher server (via `args.rm_url`) with every sample to obtain token-level logprobs.
  - `post_process_rewards` trims the teacher logprobs to the generated response span and writes the tensors back to each `Sample` to compute advantages.
- `run-qwen3-8B-opd.sh` launches an SGLang teacher server, then submits a Ray job that runs `train.py`.
- `run-qwen3-8B-opd-megatron.sh` uses Megatron-loaded teacher model (no external server needed).
- `../opsa/run-qwen3-1.7B-opd-opsa-study.sh` is the parameterized four-GPU
  Qwen3-1.7B OPD/OPSA comparison used on Arrhenius.

## Arrhenius Qwen3-1.7B comparison defaults

`../opsa/run-qwen3-1.7B-opd-opsa-study.sh` keeps the released Qwen3-1.7B
OPD/OPSA experiment settings fixed by default. The only intended resource
change is the four-GPU layout: two actor GPUs and two rollout GPUs.

| Setting | Default |
|---|---:|
| rollout/train steps | 700 |
| rollout batch size | 64 |
| samples per training prompt | 1 |
| global batch size | 64 |
| training response limit | 12000 |
| evaluation response limit | 32768 |
| evaluation interval | 20 |
| samples per evaluation prompt | 32 |
| training sampling | temperature 1.0, top-k -1, top-p 1.0 |
| evaluation sampling | temperature 0.7, top-k 20, top-p 0.8 |
| learning rate | 1e-6, constant |
| prompt mode | non-thinking (`--disable-thinking`) |
| resources | 2 actor GPUs + 2 rollout GPUs |

Vanilla OPD uses an independent `Qwen3-4B-Instruct-2507` SGLang teacher and
zero task reward. It never falls back to the 1.7B student/reference checkpoint
as its teacher. Because Arrhenius allocations are limited to four GPUs, the
local teacher is co-located on the first rollout GPU with conservative memory
fractions; set `OPD_TEACHER_URL` to use a separately hosted teacher instead.
The launcher saves optimizer and RNG state and resumes automatically when its
save directory contains a checkpoint.

The default remains non-thinking for both training rollout and evaluation.
Do not remove `--disable-thinking` for a comparison run unless the run is
explicitly designated as a thinking ablation.

## Running the example

### Using SGLang Teacher (External Server)

1. Download or prepare the required checkpoints and data.
```bash
hf download Qwen/Qwen3-32B --local-dir /root/Qwen3-32B
hf download Qwen/Qwen3-8B --local-dir /root/Qwen3-8B
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/dapo-math-17k
```

2. Run the hf to mcore for student model conversion:
```bash
cd /root/slime
source scripts/models/qwen3-8B.sh

PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/Qwen3-8B \
    --save /root/Qwen3-8B_torch_dist
```

3. Run on-policy distillation:
```bash
bash examples/on_policy_distillation/run-qwen3-8B-opd.sh
```

### Using Megatron Teacher (No External Server)

1. Prepare student checkpoint (same as above).

2. **IMPORTANT**: Convert your teacher model to Megatron format (change the path to your actual teacher):
```bash
# This example uses the same model as both student and teacher (for demonstration only)
# In practice, use a different (stronger) model as the teacher!
cd /root/slime
source scripts/models/qwen3-8B.sh  # Or your teacher model config

PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/YourTeacherModel \
    --save /root/YourTeacherModel_torch_dist
```

3. Edit `run-qwen3-8B-opd-megatron.sh` to update paths:
   - Change `--opd-teacher-load` to your teacher model path
   - Adjust `--opd-kl-coef` based on your task

4. Run:
```bash
bash examples/on_policy_distillation/run-qwen3-8B-opd-megatron.sh
```


# Preliminary Results
Using Qwen3-8B-Base model sfted on part of the [OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) dataset, we performed on-policy distillation with a Qwen3-32B teacher on the remaining data. Evaluation on Math500 shows:

|                                  | Pass@1 |
|-----------------------------------------------|--------|
| Qwen3-8B-Base + SFT                           | 76%    |
| Qwen3-8B-Base + SFT + On-Policy Distillation  | 94%    |





# FAQ
1. **Why are there two OPD modes?**
   - `sglang` mode: The teacher runs on an independent SGLang server. This is useful when the teacher has a different architecture or is too large to load together with the policy model.
   - `megatron` mode: The teacher is loaded into Megatron using the same parameter loading mechanism as the reference model. This requires the teacher to have the same architecture as the policy model.

2. **How do I use Megatron-based teacher instead of SGLang server?**
   Replace your OPD arguments:
   ```bash
   # Instead of:
   --use-opd --opd-type sglang --opd-kl-coef 1.0
   # Use:
   --use-opd --opd-type megatron --opd-kl-coef 1.0 --opd-teacher-load /path/to/teacher_checkpoint
   ```

3. **What happens if I set wrong arguments?**
   The system will raise clear errors:
   - `--use-opd` without `--opd-type`: Error asking you to specify type
   - `--opd-type megatron` without `--opd-teacher-load`: Error asking for teacher checkpoint
   - `--opd-type sglang` with `--opd-teacher-load`: Error indicating conflict


# References
1. https://thinkingmachines.ai/blog/on-policy-distillation/
2. https://arxiv.org/abs/2306.13649
3. https://arxiv.org/abs/2306.08543
