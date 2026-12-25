# Active OPSA / OPD experiments

Last updated: 2026-10-11

This file records submitted or planned work that is not yet fully represented
in `experiment_results.json`. Completed numerical results should eventually be
copied into the generated JSON/Markdown registry.

## SuRe related-work reproduction: Qwen3-1.7B -> Qwen3-4B-Instruct-2507

Submitted on 2026-10-11. This implements Surprise-aware Reweighting (SuRe)
from arXiv:2608.25643 as a separate `--opd-loss-type=sure` objective:

```text
w_t = 1 + alpha * (1 - stop_gradient(pS_t))
L_t = w_t * 0.5 * (log pT_t - log pS_t)^2
```

The ordinary valid-token denominator is retained (the weights are not
mean-normalized), and the paper's main `alpha=1.0` setting is used. This method
further emphasizes low-student-probability tokens and is therefore an
opposite-direction comparison to Bernoulli OPD.

The formal experiment changes only the loss relative to the established
seed-1234 Qwen3-1.7B -> Qwen3-4B-Instruct-2507 no-thinking configuration:

- DAPO math training data; batch size 64; one rollout per prompt;
- learning rate `1e-6`; 200 updates; training response cap 12,000;
- AIME24 Avg@32 every 20 updates with 32,768-token evaluation cap;
- four GH200 GPUs (`2 actor + 2 rollout`); seeds 1234/42;
- retain AIME24-best and final checkpoints, then evaluate the best checkpoint
  on AIME25, HMMT25, AMC23 and MATH500.

Submitted dependency chain:

| Stage | Slurm job | Dependency |
|---|---:|---|
| Compute-node unit tests | 3650916 | none |
| One-step end-to-end smoke | 3650917 | afterok:3650916 |
| Formal 200-step training | 3650918 | afterok:3650917 |
| Best-checkpoint expanded evaluation | 3650919 | afterok:3650918 |

Formal output directory:

```text
/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/outputs/
qwen3-1.7b-opd-sure-a1-all-200-s1234
```

## Open question: when does Bernoulli OPD outperform Vanilla OPD?

Current experiments do not yet provide a single explanation that generalizes
across student/teacher pairs:

- Qwen3-1.7B learning from Qwen3-4B shows a clear Bernoulli-over-Vanilla gain;
- DeepSeek-R1-Distill-Qwen-1.5B learning from JustRL-DeepSeek-1.5B shows little
  separation between Bernoulli and Vanilla;
- Qwen3-1.7B learning from Qwen3-8B shows weak training gains for both methods.

The signed probability-gap curves alone do not explain the difference.  The
working question is whether the outcome depends jointly on teacher usefulness,
the amount of teacher/student disagreement, its distribution over student
probability bins, token mass in those bins, gradient signal-to-noise ratio, and
whether teacher corrections align with answer correctness.  This remains an
open analysis item and should not yet be reduced to a claim based only on mean
`|pT-pS|`.

Filesystem note (2026-10-06): the DeepSeek/JustRL base weights remain, but the
trained Vanilla, geometry-corrected, and Bernoulli checkpoint weight shards
were deleted.  Their output directories contain only small retention markers
and rollout dataset-state files, so those runs cannot be resumed or evaluated
from the retained directories.

## Qwen3-8B Bernoulli OPD 5x-learning-rate ablation

Submitted on 2026-10-06 as Slurm job `3443572`:

- student: Qwen3-1.7B;
- teacher: Qwen3-8B;
- loss: Bernoulli OPD over all response tokens;
- no thinking;
- learning rate: `5e-6` (5x the standard `1e-6` rate);
- 60 updates, global batch size 64;
- training/evaluation response caps: 8192/32768 tokens;
- AIME24 Avg@32 every 20 updates;
- four GH200 GPUs (`2 actor + 2 rollout`);
- model seed 1234, rollout/evaluation seed 42;
- retain AIME24-best and final model checkpoints without optimizer state.

Output directory:

```text
/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/outputs/qwen3-1.7b-qwen3-8b-opd-bernoulli-lr5x-60-s1234-avg32
```

Slurm log:

```text
/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/logs/study-q8b32-bern-lr5x-3443572.log
```

## Expanded benchmark evaluation

All evaluations use four GH200 GPUs (`2 actor + 2 rollout`), no thinking,
temperature `0.7`, top-p `0.8`, top-k `20`, and maximum response length
`32768`.

Dataset sampling:

- AIME24, AIME25, HMMT25 and AMC23: 32 samples per problem;
- MATH500: 4 samples per problem.

Submitted jobs:

| Condition | Checkpoint / seed | Slurm job | Evaluation scope |
|---|---|---:|---|
| Base Qwen3-1.7B | rollout seed 42 | 3252705 | AIME24/25, HMMT25, AMC23, MATH500 |
| Base Qwen3-1.7B | rollout seed 43 | 3252706 | AIME24/25, HMMT25, AMC23, MATH500 |
| Base Qwen3-1.7B | rollout seed 44 | 3252707 | AIME24/25, HMMT25, AMC23, MATH500 |
| Geometry-corrected OPD | AIME24-best step 39 | 3252708 | AMC23, MATH500 |
| Bernoulli OPD seed 1234 | AIME24-best step 39 | 3252709 | AMC23, MATH500 |
| Bernoulli OPD seed 5678 | AIME24-best step 39 | 3252710 | AMC23, MATH500 |

The above jobs depend on dataset-preparation job `3252704`.

Completion snapshot (2026-10-02): jobs `3252704` through `3252710` all
completed successfully. The newly added benchmark results are Avg@32 for
AMC23 and Avg@4 for MATH500:

| Condition | Evaluation seed | AMC23 Avg@32 | MATH500 Avg@4 |
|---|---:|---:|---:|
| Base Qwen3-1.7B | 42 | 47.50% | 70.65% |
| Base Qwen3-1.7B | 43 | 44.53% | 70.60% |
| Base Qwen3-1.7B | 44 | 43.28% | 70.85% |
| Base Qwen3-1.7B mean | 42/43/44 | 45.10% | 70.70% |
| Geometry-corrected OPD, AIME24-best step 39 | 42 | 75.39% | 85.60% |
| Bernoulli OPD seed 1234, AIME24-best step 39 | 42 | 78.67% | 87.65% |
| Bernoulli OPD seed 5678, AIME24-best step 39 | 42 | 78.91% | 86.95% |

For reference, the three base-model evaluation seeds also completed the
original three benchmarks:

| Evaluation seed | AIME24 Avg@32 | AIME25 Avg@32 | HMMT25 Avg@32 |
|---:|---:|---:|---:|
| 42 | 12.08% | 9.79% | 5.10% |
| 43 | 13.96% | 8.54% | 6.67% |
| 44 | 14.27% | 9.58% | 5.62% |
| mean | 13.44% | 9.31% | 5.80% |

## Bernoulli OPD third standard seed

The old dense-evaluation `v3` experiment (seed 91011, 50 updates, Avg@8 every
2 updates) was removed on 2026-10-02. Its logs, central registry entry, and
checkpoint directory were permanently deleted.

Replacement experiment:

- student: Qwen3-1.7B;
- teacher: Qwen3-4B-Instruct-2507;
- loss: Bernoulli OPD, all tokens;
- training seed: `13579`;
- rollout seed: `44`;
- no thinking;
- 200 updates;
- AIME24 Avg@32 every 20 updates;
- retain AIME24-best checkpoint and final checkpoint;
- train job: `3252746`;
- dependent best-checkpoint evaluation job: `3252747`;
- post-training evaluation: AIME25/HMMT25/AMC23 Avg@32 and MATH500 Avg@4.

Training output:

```text
/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa/outputs/
qwen3-1.7b-opd-bernoulli-all-200-s13579
```

Final early-stop status (2026-10-02): at the user's request, training job
`3252746` was cancelled after 59 updates because the later checkpoint was not
expected to improve on the established early peak. The obsolete afterok job
`3252747` was also cancelled. Recorded AIME24 values were 12.08% at step 0,
19.69% at step 19, and 40.21% at step 39; step 39 remains the retained best
checkpoint. Direct expanded-evaluation job `3255479` was submitted without a
dependency to evaluate step 39 on AIME25, HMMT25 and AMC23 at Avg@32 and
MATH500 at Avg@4 (rollout seed 44).

This establishes three Bernoulli training seeds (`1234`, `5678`, `13579`), but
the third is an explicitly early-stopped run rather than a full 200-update run.
That distinction must be retained in aggregate reporting.

## Proposed second student/teacher configuration

Revised recommendation after comparing three candidates on 2026-10-02:

```text
primary validation pair:
  student: DeepSeek-R1-Distill-Qwen-1.5B
  teacher: DeepSeek-R1-Distill-Qwen-7B
  mode: native long-thinking

cheap fallback / scale ablation:
  student: Qwen3-0.6B
  teacher: Qwen3-1.7B
  mode: non-thinking

later teacher-strength ablation (not the first validation pair):
  student: DeepSeek-R1-Distill-Qwen-1.5B
  teacher: Skywork-OR1-Math-7B
  mode: native long-thinking
```

Why the DeepSeek-R1-Distill 1.5B/7B pair is preferred:

- Prune-OPD (arXiv:2605.07804) already uses this exact student/teacher pair,
  so it is a recognizable OPD setting and gives us a published recipe to
  reproduce before changing the loss.
- Both models are derived from Qwen2.5-Math and use the DeepSeek-R1 distillation
  format, which keeps sampled-token scoring and tokenizer alignment relatively
  controlled.
- The 1.5B student should avoid more of the AIME floor effect expected from
  Qwen3-0.6B while still being close to the memory footprint of the current
  1.7B student.
- It tests a different post-training lineage and native long-reasoning regime
  from the current Qwen3 non-thinking setup.

Important claim boundary:

- This pair adds model-generation and post-training-lineage diversity, but it
  does **not** establish non-Qwen architectural generalization. DeepSeek's model
  card identifies the 1.5B and 7B checkpoints as Qwen2.5-Math derivatives.
- Skywork-OR1-Math-7B also does not solve that issue: it is an RL-trained
  continuation of DeepSeek-R1-Distill-Qwen-7B and is tagged as Qwen2.
- If architectural diversity becomes essential, a later experiment needs a
  genuinely non-Qwen student/teacher pair with compatible tokenization. That
  will require separate runtime and memory validation.

Why Skywork is deferred:

- It is a substantially stronger math teacher than DeepSeek-R1-Distill-Qwen-7B,
  so a first run would confound the proposed loss with teacher strength and a
  larger teacher/student policy gap.
- The Prune-OPD paper's high-overlap Skywork setting uses a 7B student, not the
  proposed 1.5B student; the 1.5B/Skywork pairing is therefore not the same
  published control.
- Its tokenizer, special-token IDs, and chat template must be checked against
  the 1.5B student before token-level OPD.

Conservative first smoke configuration for DeepSeek-R1-Distill 1.5B/7B:

```text
actor GPUs:                    2
rollout GPUs:                  2
tensor parallel size:          1
rollout max response length:   8192 initially
eval max response length:      31744 or 32768
max tokens per actor GPU:      8192
rollout mem fraction:          0.30
teacher mem fraction:          0.25
teacher chunked prefill:       2048
teacher CUDA graph:            disabled for initial smoke
global batch size:             64 after smoke validation
```

The effective per-GPU memory observed in prior jobs is about 95 GiB, and a
previous 1.7B/4B colocated configuration OOMed near that limit. Therefore the
7B teacher must first pass tokenizer equality checks, model conversion, a
teacher-scoring smoke, and a one-step end-to-end smoke. Start the smoke with a
smaller rollout batch if needed, then restore the published/comparable batch
configuration. Do not submit the full experiment matrix before these checks.

Staged validation jobs submitted on 2026-10-02:

| Stage | Slurm job | Dependency | Intended result |
|---|---:|---|---|
| Download, tokenizer check, and conversion | 3252957 | none | Both HF and torch_dist checkpoints plus `tokenizer_compatibility.json` |
| Standalone teacher scoring smoke | 3252958 | afterok:3252957 | Exact token-ID and finite response-logprob validation with teacher CUDA graphs disabled |
| One-step four-GPU OPD smoke | 3252959 | afterok:3252958 | 2 actor + 2 rollout end-to-end rollout, teacher scoring, backward, optimizer step, and weight sync |

The first chain stopped in job `3252957` after both downloads completed: the
reporting code accessed a Transformers config attribute (`rope_theta`) that is
present in the raw JSON but not exposed by the installed `Qwen2Config`. Jobs
`3252958` and `3252959` were consequently cancelled by dependency. During the
fix, the raw configs also established two differences from the generic Qwen2.5
scripts that must be preserved: both DeepSeek checkpoints use untied embeddings
and the 7B checkpoint uses rotary base 10000.

Corrected replacement chain:

| Stage | Slurm job | Dependency |
|---|---:|---|
| Cached download, tokenizer check, and conversion | 3255368 | none |
| Standalone teacher scoring smoke | 3255369 | afterok:3255368 |
| One-step four-GPU OPD smoke | 3255370 | afterok:3255369 |

The replacement preparation job `3255368` downloaded from cache successfully
but stopped before conversion because the installed Transformers version
returns a `BatchEncoding` from `apply_chat_template`, which the JSON report
could not serialize. Jobs `3255369` and `3255370` were cancelled by dependency.
The compatibility checker and teacher smoke now normalize that object to a
plain token-ID list. A third replacement chain was submitted:

| Stage | Slurm job | Dependency |
|---|---:|---|
| Cached download, tokenizer check, and conversion | 3265498 | none |
| Standalone teacher scoring smoke | 3265499 | afterok:3265498 |
| One-step four-GPU OPD smoke | 3265500 | afterok:3265499 |

Final result: all three jobs completed successfully on 2026-10-02.

- Both Hugging Face checkpoints and both Megatron `torch_dist` checkpoints are
  present.
- Student and teacher tokenizer length is 151665; vocabulary mappings,
  tokenizer-file hashes, added vocabulary, special-token mappings/IDs, probe
  encodings, and chat-template token IDs all match exactly.
- Standalone 7B teacher scoring passed with CUDA graphs disabled and memory
  fraction 0.25. Every returned token ID matched and all response-token
  log-probabilities were finite.
- The four-GPU native-thinking Vanilla OPD smoke completed rollout, teacher
  scoring, backward, optimizer step, diagnostic logging, checkpoint save, and
  rollout weight synchronization. Step-0 loss was finite (`0.1679961`), grad
  norm was finite (`3.4581`), and no OOM occurred.

This validates the runtime and memory layout for a longer DeepSeek-R1-Distill
1.5B student / 7B teacher experiment. It does not yet establish the full-run
response-length memory margin because the smoke capped responses at 512 tokens.

The smoke uses native DeepSeek-R1 thinking, Vanilla OPD, a 512-token response
cap, rollout batch/global batch 4, rollout memory fraction 0.30, teacher memory
fraction 0.25, teacher chunked prefill 2048, and teacher CUDA graphs disabled.
No full training experiment is included in this chain.

### DeepSeek 8192-token colocated-memory smoke (2026-10-02)

Slurm job `3300427` repeated the one-step four-GPU smoke with native thinking,
two actor GPUs, two rollout GPUs, rollout/global batch size 2, response cap
8192, and actor max tokens per GPU 8192. The 7B teacher remained colocated on
rollout GPU slot 2 with memory fraction 0.25, chunked prefill 2048, and teacher
CUDA graphs disabled; rollout memory fraction remained 0.30.

The job completed successfully (`COMPLETED`, exit `0:0`) in 7m09s. Both
responses reached exactly 8192 tokens (`response_len mean/min/max = 8192`,
`truncated_ratio = 1.0`). The teacher scored both approximately 8.3k-token
prompt-plus-response sequences through 2048-token prefill chunks, after which
the actor completed forward/backward, optimizer step, diagnostics, and weight
synchronization. Step-0 loss was `0.1446243` and grad norm was `1.218918`.
There was no CUDA OOM or other memory error. This validates the intended
teacher/rollout colocated layout for a small batch of worst-case 8192-token
responses; it is not a claim that a larger rollout batch has the same margin.

Logs:

- `logs/dsr1-opd-long8192-smoke-3300427.slurm.log`
- `logs/deepseek-r1-distill-opd-long8192-smoke-3300427.log`
- `logs/deepseek-r1-7b-teacher-e2e-3300427.log`

### DeepSeek formal-configuration smoke (2026-10-02)

Slurm job `3302329` tested one complete Vanilla OPD update using the intended
formal-training workload rather than the small smoke dataset: full DAPO-Math
data, native thinking, rollout/global batch 64, one sample per prompt, maximum
response length 16384, actor max tokens per GPU 16384, two actor GPUs, and two
rollout GPUs. The colocated 7B teacher retained memory fraction 0.25, chunked
prefill 2048, and disabled CUDA graphs; rollout memory fraction remained 0.30.

The job completed successfully (`COMPLETED`, exit `0:0`) in 8m54s. All 64
rollouts and teacher-scoring requests completed, followed by actor
forward/backward, optimizer step, diagnostics, and rollout weight sync. The
response-length distribution was mean 8104.59, median 6888, min 795, and max
16384; five of 64 responses hit the cap (`truncated_ratio = 0.078125`). Rollout
generation took 108.14s. Step-0 loss was `0.1330972` and grad norm was
`0.5516941`.

The busiest actor rank reached 78.24 GiB used out of the runtime-reported 95
GiB immediately before memory clearing, leaving 16.76 GiB free. The other actor
rank reached 50.10 GiB used. No CUDA OOM or other memory error occurred. Thus
the 16K/batch-64 configuration is viable on four GH200s, but the actor-side
margin is finite and should be monitored during the first formal run.

Logs:

- `logs/dsr1-formalcfg-smoke-3302329.slurm.log`
- `logs/deepseek-r1-distill-opd-formalcfg-smoke-3302329.log`
- `logs/deepseek-r1-7b-teacher-e2e-3302329.log`

### DeepSeek Vanilla OPD formal run (paused 2026-10-03)

Slurm job `3302813` is the first formal DeepSeek-R1-Distill-Qwen experiment.
It runs Vanilla OPD for 200 updates on four GH200s (two actor and two rollout
GPUs), using the 1.5B student, colocated 7B teacher, full DAPO-Math data, native
thinking, rollout/global batch 64, response cap 16384, actor max tokens per GPU
16384, learning rate `1e-6`, and seed/rollout seed `1234/42`.

AIME24 evaluation runs every 20 updates with 32 samples per prompt, maximum
response length 32768, temperature 0.6, top-p 0.95, and top-k disabled. Training
checkpoints are written every 20 updates and the retention monitor keeps the
best AIME24 checkpoint plus the final resumable checkpoint. At the user's
request, job `3302813` was cancelled after step 99 was checkpointed so its GPUs
could be used for a longer-context evaluation. Retention keeps step 39 as the
best checkpoint (`AIME24 Avg@32 = 0.2989583333`) and step 99 as the latest
optimizer-bearing checkpoint. Resubmitting the same runner and save directory
can resume training from step 99.

Paths:

- save: `outputs/deepseek-r1-distill-opd-vanilla-200-s1234`
- training log: `logs/deepseek-r1-distill-opd-vanilla-200-s1234-3302813.log`
- Slurm log: `logs/study-dsr1-opd-vanilla-200-3302813.log`
- teacher log: `logs/deepseek-r1-7b-teacher-3302813.log`

### DeepSeek step-39 64K AIME24 evaluation (submitted 2026-10-03)

Slurm job `3307994` evaluates the retained step-39 checkpoint on AIME24 with
32 samples per problem and a 65536-token maximum response length. It preserves
the original evaluation settings: native thinking, temperature 0.6, top-p
0.95, top-k disabled, and rollout seed 42. This isolates the effect of raising
the response cap from 32768 to 65536. The original 32768-token result was
`Avg@32 = 0.2989583333`, with `pass@32 = 0.7666666667` and truncation ratio
`0.2020833333`.

Paths:

- checkpoint: `outputs/deepseek-r1-distill-opd-vanilla-200-s1234/iter_0000039`
- Slurm log: `logs/eval-dsr1-s39-aime24-64k-3307994.slurm.log`
- evaluation log: `logs/eval-deepseek-r1-distill-opd-vanilla-200-s1234-aime24-k32-rseed42-3307994.log`

### DeepSeek Vanilla OPD probability/advantage probe (submitted 2026-10-03)

This probe applies the earlier Qwen probability-distribution analysis to the
DeepSeek Vanilla OPD run. Following the original Qwen analysis, the untrained
student0 is the only model that generates the analyzed trajectories. The exact
same sampled tokens are then compared as `student0 vs 7B teacher` and
`student0 vs step99`. This directly tests whether the initial teacher/student
signal is small and whether the trained checkpoint moved in the teacher's
direction.

The output reproduces the four Qwen diagnostics: student sampled-token
log-probability distribution, absolute teacher/student probability gap,
absolute log-ratio advantage, and Vanilla-OPD gradient proxy
`|log pT - log pS| (1 - pS)`. It additionally records closeness thresholds,
advantage sign, high-confidence-token share, high-confidence gradient-mass
share, step99/teacher sign agreement, direction cosine, and whether step99
shrinks the teacher gap. Native thinking is retained. Student0 rollouts use
the training-time on-policy sampling settings (temperature 1.0, top-p 1.0,
top-k disabled) and a 16384-token cap.

Slurm chain (after job `3307994`):

- student0 generation plus teacher scoring: `3308405`
- step99 scoring on the fixed student0 tokens: `3308406`
- analysis/plots: `3308407`

The earlier over-broad jobs `3308102`–`3308105` and runtime check `3308111`
were cancelled before they started.

Results will be written under
`results/deepseek-r1-distill-opd-fixed-probe-s1234/analysis/`.

Final status: GPU collection jobs `3308405` and `3308406` completed. The first
summary job `3308407` failed only because matplotlib was absent from the
validated runtime; no probe data was lost. Dependency-free SVG/CSV summary job
`3310684` then completed successfully in 27 seconds. The final summary uses
1,390,837 tokens from 120 student0-generated AIME24 trajectories. Student0 vs
teacher has median/mean absolute log-probability gap `0.045275/0.263068`; 73.26%
of tokens have gap at most 0.25. Step99 changes are much smaller than the
teacher signal: median/mean absolute change `0.010334/0.052466`. Only 55.76% of
step99 token changes agree with the teacher direction, direction cosine is
0.2540, and the teacher gap shrinks on 50.90% of tokens. Thus the teacher is
close on the majority of sampled tokens, especially high-confidence tokens,
while step99 only weakly follows the remaining teacher signal.

The 64K step39 AIME24 evaluation job `3307994` also completed. Relative to the
original 32K evaluation, Avg@32 changed from `0.298958` to `0.301042`, mean
response length rose from `17522` to `23499`, truncation fell only from
`20.21%` to `18.75%`, repetition rose from `11.46%` to `16.98%`, and pass@32
changed from `76.67%` to `73.33%`. Raising the cap therefore produced no
material accuracy improvement and substantially longer outputs.

### Qwen3-0.6B student / Qwen3-4B teacher feasibility baseline (2026-10-03)

The proposed low-cost pair uses `Qwen3-0.6B` as the student and
`Qwen3-4B-Instruct-2507` as the teacher. Preparation job `3310943` downloaded
and converted the 0.6B student and completed successfully. A full tokenizer
comparison found identical vocabulary mappings, tokenizer sizes, added-token
mappings, special-token IDs, EOS/PAD IDs, and probe-token encodings. The pair
is therefore compatible with sampled-token OPD teacher scoring. The detailed
report is at `results/qwen3-0.6b-vs-qwen3-4b/tokenizer_compatibility.json`.

Baseline job `3310944` evaluated the untrained student on AIME24 using the
project's no-thinking Qwen protocol: 30 problems, 32 samples per problem,
temperature 0.7, top-p 0.8, top-k 20, response cap 32768, and rollout seed 42.
It completed successfully with the following results:

- Avg@32 / pass@1: `0.0260417` (25 correct samples out of 960)
- pass@2: `0.042608`
- pass@4: `0.063412`
- pass@8: `0.090947`
- pass@16: `0.130108`
- pass@32: `0.166667` (5 of 30 problems solved at least once)
- mean / median response length: `2372.1 / 1303` tokens
- truncation ratio: `0.022917` (22 of 960 responses)
- repetition fraction: `0.027083`

Logs:

- `logs/eval-qwen3-0.6b-base-aime24-k32-rseed42-3310944.log`
- `logs/qwen3-0.6b-aime24-base-3310944.slurm.log`

The pair is technically viable and offers a large teacher/student capacity
gap, but the student's 2.60% AIME24 baseline is close to a floor. It is better
suited to a low-capacity stress test or a short pilot than to the primary
second-model validation unless early training demonstrates a clear lift.

### DeepSeek-R1-Distill student / JustRL-1.5B teacher smoke (2026-10-03)

This configuration keeps `DeepSeek-R1-Distill-Qwen-1.5B` as the student and
replaces the earlier 7B teacher with `hbx/JustRL-DeepSeek-1.5B`. JustRL is
derived from the exact same student architecture, making this a same-size but
stronger-policy teacher configuration.

Slurm job `3311207` downloaded the teacher and completed the compatibility
check. Student and teacher have identical Qwen2 architectures, complete
vocabulary mappings, tokenizer sizes, added tokens, special-token IDs, and
chat-template token IDs. The report is at
`results/deepseek-r1-distill-justrl-teacher/tokenizer_compatibility.json`.

Teacher-scoring job `3311208` completed successfully with CUDA graphs disabled
and static memory fraction 0.25. Every returned token ID matched the student's
sampled token ID and every response-token log probability was finite. The
teacher loaded 3.51 GiB of weights. The report is at
`results/deepseek-r1-distill-justrl-teacher/teacher_scoring_smoke.json`.

Four-GPU 1-step end-to-end Vanilla OPD smoke job `3311209` was cancelled while
still pending, at the user's request, after the tokenizer and teacher-scoring
checks had passed. It consumed no GPU time.

Formal job `3311391` was then submitted for 200 Vanilla OPD updates with two
actor and two rollout GPUs. It preserves the earlier DeepSeek formal protocol:
native thinking, DAPO-Math training data, rollout/global batch 64, response cap
16384, actor max tokens per GPU 16384, seed/rollout seed 1234/42, and learning
rate `1e-6`. AIME24 evaluation runs every 20 updates with 32 samples per
problem, response cap 32768, temperature 0.6, top-p 0.95, and top-k disabled.
Checkpoint retention keeps the best AIME24 checkpoint and the final resumable
checkpoint. The only substantive model change from the earlier formal run is
the teacher: `JustRL-DeepSeek-1.5B` replaces
`DeepSeek-R1-Distill-Qwen-7B`.

Paths:

- save: `outputs/deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234`
- Slurm log: `logs/study-dsr1-justrl-opd200-3311391.log`
- training log: `logs/deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234-3311391.log`
- teacher log: `logs/justrl-deepseek-1.5b-teacher-3311391.log`

### DeepSeek student / JustRL teacher fixed probability probe (submitted 2026-10-03)

Slurm job `3311526` uses the untrained
`DeepSeek-R1-Distill-Qwen-1.5B` student to generate a fixed set of AIME24
trajectories, then scores the exact same response tokens with
`JustRL-DeepSeek-1.5B`. The collection uses native thinking, four samples per
problem (120 trajectories), response cap 16384, temperature 1.0, top-p 1.0,
and top-k disabled. This matches the training-time on-policy sampling regime
while keeping the student-generated trajectories fixed for both models.

Dependent summary job `3311527` produces six dependency-light SVG plots:

1. sampled-token student probability distribution;
2. absolute probability gap `|pT-pS|`;
3. relative probability gap `|pT-pS| / max(pS, 1e-12)`;
4. token-level OPD advantage `log pT-log pS`;
5. per-trajectory mean advantage;
6. per-trajectory sum of advantages.

It also writes `summary.json`, `summary.md`, and
`per_sequence_statistics.csv`. Relative-gap plots use
`log10(1+relative_gap)` so extremely small student probabilities do not make
the visualization unreadable.

Paths:

- results: `results/deepseek-r1-distill-justrl-base-probe-s1234/analysis`
- probe Slurm log: `logs/slurm-dsr1-justrl-probe-3311526.out`
- plotting Slurm log: `logs/slurm-dsr1-justrl-plots-3311527.out`

### JustRL-teacher extension and loss comparison (submitted 2026-10-03)

The completed Vanilla run was still improving at step 199, so three four-GPU
jobs were submitted with the same DeepSeek student / JustRL teacher protocol.
All use two actor and two rollout GPUs, native thinking, batch 64, training
response cap 16384, AIME24@32 evaluation every 20 updates with response cap
32768, seed/rollout seed 1234/42, and best-plus-final checkpoint retention.

- `3322813`: resume the existing Vanilla checkpoint with optimizer state at
  step 199 and train through step 399 (`NUM_ROLLOUT=400`). Its output remains
  under `outputs/deepseek-r1-distill-opd-vanilla-justrl-teacher-200-s1234` so
  the optimizer, evaluation history, and retention state remain continuous.
- `3322814`: train Geometry-corrected OPD from the untrained student through
  step 199, using loss type `geometry_corrected` and all response tokens. Save
  directory:
  `outputs/deepseek-r1-distill-opd-geometry-corrected-justrl-teacher-200-s1234`.
- `3322815`: train unclipped Bernoulli OPD from the untrained student through
  step 199, using loss type `bernoulli`, clip `0.0`, and all response tokens.
  Save directory:
  `outputs/deepseek-r1-distill-opd-bernoulli-justrl-teacher-200-s1234`.

Before submission, five obsolete smoke checkpoint directories were explicitly
approved for deletion. Their logs and result records remain, but the smoke
model states are not recoverable without rerunning: `opd-vanilla-4b-smoke-fix-3004163`,
`qwen3-1.7b-opd-power-a0p5-smoke`,
`deepseek-r1-distill-opd-formalcfg-smoke-3302329`,
`deepseek-r1-distill-opd-long8192-smoke-3300427`, and
`deepseek-r1-distill-opd-vanilla-smoke-3265500`. This recovered about 118 GiB
and left about 210 GiB free before the three jobs were submitted.

Slurm logs:

- `logs/study-dsr1-justrl-vanilla400-3322813.log`
- `logs/study-dsr1-justrl-geometry200-3322814.log`
- `logs/study-dsr1-justrl-bernoulli200-3322815.log`

Vanilla continuation job `3322813` failed during checkpoint initialization
before generating or training any new rollout. The step-199 model and optimizer
checkpoint remained intact. Megatron rejected the new 400-step scheduler
horizon because the checkpoint recorded the original 200-step total
(`lr_decay_steps` 12800 samples versus the new 25600 samples). This was not an
OOM and did not indicate checkpoint corruption.

The runner now has an explicit continuation-only
`OVERRIDE_OPT_PARAM_SCHEDULER` switch, which passes Megatron's
`--override-opt-param-scheduler`. This preserves the loaded optimizer state and
step count while accepting the extended total horizon. The learning-rate style
is constant at `1e-6`, so no decay curve is restarted or silently reshaped.
Replacement Vanilla job `3322880` was submitted from the clean step-199
checkpoint. Geometry job `3322814` and Bernoulli job `3322815` were unaffected
and remained running.

### Corrected five-figure probability-bin analysis (completed 2026-10-03)

The fixed untrained-student / JustRL-teacher probe was re-summarized using the
same ten student sampled-token probability bins as the original Qwen analysis:
`0.0-0.1` through `0.9-1.0`. Jobs `3322974` and `3322987` completed the
statistics and final axis-scaled figures, respectively. No rollout or model
scoring was repeated; both jobs read the existing 120 fixed trajectories and
1,408,577 paired response-token scores.

The five figures report token share, mean signed probability difference
`pT-pS`, mean absolute OPD log-ratio `|log pT-log pS|`, mean per-token Vanilla
OPD gradient proxy `|log pT-log pS|(1-pS)`, and each bin's share of total
gradient-proxy mass. Outputs are under
`results/deepseek-r1-distill-justrl-base-probe-s1234/analysis/probability_bins/`
and include SVG/PNG figures, `binned_statistics.csv`, `summary.json`, and
`summary.md`.

### DeepSeek / JustRL continuations (submitted 2026-10-04)

Three independent four-GPU jobs are running without dependencies, all with the
same formal configuration and optimizer-bearing checkpoints:

- `3333044`: Vanilla OPD, restored step 399 and targeting step 599;
- `3333045`: Geometry-corrected OPD, restored step 199 and targeting step 399;
- `3333046`: Bernoulli OPD, restored step 79 and targeting step 399.

All three use `--override-opt-param-scheduler` because their constant-LR
scheduler horizons were extended. The logs confirmed successful Megatron model
and optimizer checkpoint restoration at the stated iterations.

The preceding Bernoulli job stopped after step 79 because one long teacher
scoring response contained a corrupt returned token ID. Teacher scoring now
asks SGLang to start log-probability output one context token before the
response, slices that leading context entry, retains strict
length/token/finite-value validation, and retries an invalid response up to
three times rather than accepting or skipping it.

Initial continuation jobs `3332952`-`3332954` exposed that SGLang returns a
`None` log-probability exactly at `logprob_start_len`; strict validation stopped
all three before an optimizer update. The boundary was corrected and
compute-node job `3333017` passed all 20 OPD scoring tests. Replacement jobs
`3333044`-`3333046` restored the expected iterations and each completed its
first 64-sample rollout/teacher-scoring batch with no traceback or teacher
alignment error.

### Probability-bin-balanced Bernoulli OPD (submitted 2026-10-12)

This ablation starts from Bernoulli OPD and partially corrects the observed
imbalance in total sampled-token gradient mass across ten student-probability
bins. For occupied bin `b`, it measures
`M_b = sum |pS-pT|` over selected valid response tokens and assigns the
detached per-token weight `(mean_b M_b / M_b)^alpha`. Weights are normalized
to valid-token mean one and uniformly shrunk toward one when necessary to
remain in `[1/max_weight, max_weight]`. The formal configuration is
`alpha=0.5`, 10 bins, and `max_weight=5`; `alpha=0` exactly recovers ordinary
Bernoulli OPD.

Only the established Qwen3-1.7B student -> Qwen3-4B-Instruct-2507 teacher
setting is being run. It uses non-thinking rollouts, LR `1e-6`, batch 64,
training response cap 12000, 60 updates, and AIME24 Avg@32 evaluation every 20
updates with response cap 32768. Checkpoint retention keeps the best AIME24
checkpoint plus the final model checkpoint; optimizer state is omitted for
this short ablation.

Submitted dependency chain:

- `3716727`: one-GPU compute-node objective unit tests;
- `3716729`: four-GPU one-step end-to-end smoke after the tests pass;
- `3716734`: four-GPU 60-step formal run after the smoke passes.

Paths:

- training log:
  `logs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-60-s1234-avg32-3716734.log`;
- checkpoints:
  `outputs/qwen3-1.7b-opd-balanced-bernoulli-a0.5-b10-w5-60-s1234-avg32`.

### SuRe step-139 expanded evaluation (submitted 2026-10-12)

Further SuRe training was stopped after the continuation reached and safely
saved step 199, then its in-training AIME24 evaluation exhausted rollout-GPU
memory. Step 139 remains the AIME24 Avg@32-selected best checkpoint at
35.1042%. Two independent four-GPU jobs evaluate that fixed checkpoint on the
four remaining benchmarks with the original 32768 response cap and no-thinking
sampling: AIME25/HMMT25/AMC23 Avg@32 and MATH500 Avg@4. Each job writes a
restartable rollout dump every eight completed responses and does not rerun
AIME24.

### Hybrid OPD at pS=0.5 (submitted 2026-10-13)

This run uses the established Qwen3-1.7B student and
Qwen3-4B-Instruct-2507 no-thinking teacher. Tokens with detached on-policy
student probability strictly above `0.5` use Bernoulli OPD; tokens at or below
`0.5` use Vanilla OPD. All response tokens remain selected.

- training/evaluation seeds: `1234` / `42`;
- LR `1e-6`, batch 64, 200 updates;
- rollout cap 12000;
- AIME24 Avg@32 every 20 updates with response cap 32768;
- verify evaluations for steps 19, 39, ..., 199 before pruning;
- retain only the AIME24-best checkpoint after successful completion.

Submitted chain: unit tests `3787932`, four-GPU 1-step smoke `3787933`, and
four-GPU formal run `3787934`. Output directory:
`outputs/qwen3-1.7b-opd-hybrid-p0p5-all-200-s1234-avg32`.

### Scale-controlled high-confidence one-step analysis (submitted 2026-10-15)

This analysis reuses the exact frozen Qwen3-1.7B rollout batch and
Qwen3-4B-Instruct-2507 teacher scores from the earlier one-step causal study.
It introduces a backward-compatible OPD filter-normalization switch:

- `selected` is the historical default and averages over selected tokens;
- `valid` zeros unselected token losses but retains the denominator over all
  valid response tokens.

The controlled analysis uses `valid` normalization so token filtering does
not automatically amplify the retained-token mean. Two strict
high-confidence thresholds are evaluated independently: `pS > 0.5` and
`pS > 0.9`. Each job performs one update for Vanilla, GC-OPD, and Bernoulli,
then repeats GC-OPD and Bernoulli with their OPD coefficients chosen to match
Vanilla's measured full-parameter gradient norm on the same batch.

Submitted jobs:

- `3862638`: one-GPU compute-node compile/unit-test validation;
- `3862644`: two-GPU `pS > 0.5` analysis, dependent on `3862638`;
- `3862645`: two-GPU `pS > 0.9` analysis, dependent on `3862638`.

The initially submitted four-GPU jobs `3862639` and `3862640` were cancelled
before execution after confirming that fixed-rollout replay instantiates only
the two actor workers and does not start rollout or teacher services.

Results will be written under
`results/qwen3-1.7b-4b-highconf-one-step-p0p5-validnorm-s1234/` and
`results/qwen3-1.7b-4b-highconf-one-step-p0p9-validnorm-s1234/`.
The pre-run audit is recorded in `reports/P0_EXISTING_EVIDENCE_AUDIT.md` and
`reports/P0_EXISTING_EVIDENCE_AUDIT.json`.

### P2 high-confidence multi-step controls (cancelled 2026-10-15)

P1 showed that `pS > 0.5` selects 88.45% of tokens and did not improve the
one-step matched teacher-gap reduction over Vanilla. The stricter `pS > 0.9`
condition selects 76.72% of the frozen tokens; gradient-norm-matched Bernoulli
gave small but consistent improvements in log-gap reduction, probability-gap
reduction, toward-teacher fraction, and direction agreement. P2 therefore
uses only `pS > 0.9` with all-valid-token normalization.

Training-time checkpoint selection uses AIME24 Avg@8 every 20 steps. All
checkpoint-aligned evaluations must complete before pruning, after which only
the Avg@8-best model-only checkpoint is retained. Final Avg@32 evaluation is
deferred until the best checkpoints are identified.

Submitted independent four-GPU jobs:

- `3867319`: Vanilla, coefficient `1.0`, 200 steps;
- `3867320`: GC-OPD, initial-gradient-norm-matched coefficient
  `0.01860396271498488`, 100 steps;
- `3867321`: Bernoulli, initial-gradient-norm-matched coefficient
  `0.06778426747540062`, 100 steps.

These three jobs were cancelled after revisiting the target claim. Two had
run for less than two minutes and one was still pending. Restricting training
to `pS > 0.9` tests behavior within a selected subset, but removes the
low-confidence tokens needed to test Bernoulli OPD's cross-confidence
gradient reallocation. The completed high-confidence toy and one-step studies
remain useful mechanism evidence; this multi-step version is superseded by
the all-token scale control below.

### P2 all-token global gradient-norm control (submitted 2026-10-15)

This is the direct scale-control experiment for the paper's central claim.
All valid response tokens participate in Bernoulli OPD, preserving its
relative redistribution of gradient mass across student-confidence bins. A
single fixed global coefficient is used only to match the initial
full-parameter gradient norm to Vanilla OPD on the exact same frozen rollout:

- Vanilla, coefficient `1.0`: gradient norm `8.1392762573`;
- Bernoulli, coefficient `1.0`: gradient norm `9.9925883483`;
- Bernoulli, coefficient `0.8145313279799503`: gradient norm `8.1383786900`.

Job `3867718` runs the globally matched all-token Bernoulli objective for 100
steps on four GPUs. It uses LR `1e-6`, batch 64, non-thinking rollout cap
12000, and AIME24 Avg@8 validation every 20 steps with cap 32768. Every
checkpoint must finish evaluation before the run prunes to the Avg@8-best
model-only checkpoint. Its output directory is
`outputs/qwen3-1.7b-opd-bernoulli-alltoken-gradnorm-matched-100-s1234-avg8`.

The generic Qwen3-1.7B study runner now defaults to Avg@8 for future
training-time validation; experiments requiring Avg@32 must request it
explicitly.
### PowerOPD alpha=5 update-matched control (submitted 2026-10-16)

This control separates PowerOPD's confidence-dependent gradient redistribution
from its global optimization scale.  Job `3914887` uses the existing exact
frozen Qwen3-1.7B rollout against Qwen3-4B-Instruct-2507 and performs one
Vanilla update, one unscaled PowerOPD alpha=5 update, and one LR-matched
PowerOPD update.  The fixed LR multiplier targets the all-token post-optimizer
mean absolute change in sampled-token log probability, rather than the
sampled-logit proxy or the raw pre-clipping gradient norm.  Calibration output
is written to
`results/qwen3-1.7b-4b-poweropd-a5-update-match-s1234/summary.json`.

Dependent four-GPU job `3914888` trains the calibrated method for 200 steps
with the established 4B-teacher protocol and AIME24 Avg@8 validation every 20
steps.  It starts only after `3914887` succeeds and retains only the Avg@8-best
model-only checkpoint.  Its output directory is
`outputs/qwen3-1.7b-opd-poweropd-a5-update-matched-all-200-s1234-avg8`.

### Fixed-state confidence extension with PowerOPD (submitted 2026-10-19)

This analysis separates on-policy trajectory shift from confidence changes on
identical states.  It reuses the 120 AIME24 trajectories generated by the
untrained Qwen3-1.7B student in
`results/opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt` and
scores the exact same prefixes and sampled token IDs with the retained best
checkpoints for Vanilla step119, Geometry step39, Bernoulli step39, SuRe
step139, and scale-controlled/update-matched PowerOPD alpha=5 step119.

- `4058739`: one-GPU additional fixed-state scoring for Geometry, SuRe, and
  update-matched PowerOPD; existing Vanilla/Bernoulli scores are reused.
- `4058740`: dependent six-model fixed-state aggregation and plots.
- `4058741`: four-GPU on-policy AIME24 evaluation for update-matched PowerOPD
  step119 with `k=4`, seed 42, no thinking, temperature 0.7, top-p 0.8,
  top-k 20, and max response length 32768.
- `4058742`: dependent rebuild of the on-policy confidence-distribution CSV,
  JSON, and figures with PowerOPD included.

Fixed-state outputs are written under
`results/qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed/analysis_all_methods/`.
The extended on-policy outputs remain under
`results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/analysis/`.

### PowerOPD alpha=5 paper-recipe long horizon (submitted 2026-10-24)

Job `4376552` is a four-GPU, three-day Qwen3-1.7B ->
Qwen3-4B-Instruct-2507 PowerOPD run for 1,500 optimizer updates.  It keeps the
project's DAPO-17K data and established teacher so the result remains directly
comparable to the main Qwen setting, while matching the public PowerOPD
training recipe where the current Slime stack permits: alpha `5`, learning
rate `5e-7`, effective batch `32`, maximum response length `1024`, rollout
temperature `1.0`, top-p `0.95`, top-k `20`, constant LR after `5%` warmup,
Adam beta `(0.9, 0.999)`, weight decay `0`, and gradient clipping at `1.0`.
Training-time evaluation is disabled and does not affect the weights.

Optimizer-bearing checkpoints are written every 100 updates.  During the run,
retention preserves updates 100, 300, 500, and 1000 plus the latest complete
recovery point.  Slime's zero-based checkpoint names for the five requested
milestones are `iter_0000099`, `iter_0000299`, `iter_0000499`,
`iter_0000999`, and `iter_0001499`.  Earlier milestones are deleted only after
the runner exits successfully and the completion tracker confirms update
1500; the final optimizer-bearing checkpoint is retained.  Interrupted runs
therefore remain exactly resumable from the latest complete checkpoint.

Output:
`outputs/qwen3-1.7b-opd-poweropd-a5-paper-recipe-1500-s1234`.
