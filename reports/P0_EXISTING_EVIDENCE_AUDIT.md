# P0 Existing-Evidence Audit for Bernoulli OPD

Date: 2026-10-15

This report separates results that can be used without new inference from
claims that require a new controlled experiment. It is intended to support the
mechanistic-analysis section of the ICML draft.

## 1. Existing high-confidence-only training

All values below use Qwen3-1.7B as the student,
Qwen3-4B-Instruct-2507 as the teacher, non-thinking mode, and Avg@32.

| Method | Token set | Best step | AIME24 | AIME25 | HMMT25 | Best checkpoint |
|---|---|---:|---:|---:|---:|---|
| Vanilla OPD | all | 119 | 33.96% | 21.77% | 15.00% | retained |
| Vanilla OPD | `pS > 0.5` | 139 | 37.60% | 28.33% | 16.98% | retained |
| GC-OPD | `pS > 0.5` | 159 | 38.44% | 25.73% | 16.77% | deleted; metrics/logs retained |

Source: `examples/opsa/experiment_results.json` and the associated training
and evaluation logs.

### Interpretation boundary

The filtered runs use the historical `selected` normalization: the loss is
averaged over selected tokens. Filtering therefore both changes the token set
and amplifies the retained-token mean relative to an all-valid-token
denominator. These runs establish that high-confidence tokens can provide
useful training signal when isolated and effectively upweighted. They do not,
by themselves, isolate loss geometry from normalization scale.

The current evidence does **not** support the sentence "high-confidence-only
Vanilla OPD is ineffective." In this configuration, high-confidence-only
Vanilla outperforms full-token Vanilla on all three recorded benchmarks.

## 2. Fixed-rollout gradient allocation

The existing fixed-rollout artifacts compare Vanilla, GC-OPD, Bernoulli OPD,
Balanced Bernoulli OPD, and SuRe on identical tokens. Available quantities
include token share, mean per-token gradient proxy, and aggregate gradient
mass by student-probability bin.

Reusable sources:

- `results/paper-figures/vanilla-opd-gradient-imbalance/Figure 1 Vanilla Token Gradient Distribution.json`
- `results/paper-figures/vanilla-opd-gradient-imbalance/Figure 2 Four Loss Gradient Distribution.json`
- `results/qwen3-1.7b-fixed-rollout-4b-vs-8b/analysis/average-gradient-by-probability/`

These artifacts directly support the descriptive claim that Vanilla allocates
little total proxy mass to the highest-confidence bin despite that bin
containing most sampled tokens, while Bernoulli reallocates substantial mass
toward that region. They do not alone prove that the reallocated updates cause
better downstream accuracy.

## 3. Full-model one-step causal evidence

The existing one-step experiment starts from the same initial checkpoint and
uses the exact same saved rollout tokens and teacher scores for Vanilla,
Bernoulli, and gradient-norm-matched Bernoulli.

Key observations:

- The high-confidence bin contains 76.72% of tokens.
- Its applied gradient-mass share is 1.44% under Vanilla and 39.42% under
  Bernoulli.
- Gradient-norm matching leaves this allocation change intact.
- Mean high-confidence teacher log-gap reduction is larger under matched
  Bernoulli than Vanilla.
- The all-token probability-gap reduction is also larger under matched
  Bernoulli.

Source:
`results/qwen3-1.7b-4b-one-step-causal-s1234/analysis/summary.json`.

This is the strongest currently available evidence that Bernoulli's
redistribution survives shared-parameter backpropagation and is not merely a
larger-global-gradient effect.

## 4. Cross-teacher discrepancy evidence

The same base-student rollouts have already been scored by
Qwen3-4B-Instruct-2507 and official Qwen3-8B. Raw per-token Parquet files and
derived summaries are retained. The analysis includes signed/absolute
probability gaps, signed/absolute log-ratio advantages, Vanilla and Bernoulli
gradient masses, top-k overlap, and entropy-related summaries.

Source:
`results/qwen3-1.7b-fixed-rollout-4b-vs-8b/`.

The 4B teacher supplies substantially larger probability-space and log-space
discrepancies than the official 8B teacher on the same student trajectories.
This is consistent with the larger downstream Bernoulli gain in the 4B
setting. The Qwen3-8B-DAPO-RL teacher has not yet been scored on this exact
fixed rollout, so the current three-teacher explanation is incomplete.

The existing fixed-rollout sample contains no correct sequences. It is valid
for distributional comparison but cannot support correctness-conditioned
claims.

## 5. Training dynamics and output behavior

Bernoulli checkpoints at steps 0, 19, 39, 79, and 119 have complete rollout
and teacher-scoring analyses. Reusable quantities include confidence shares,
absolute and signed teacher gaps, Vanilla/Bernoulli counterfactual gradient
masses, top-k overlap, entropy, response length, and truncation.

Source:
`results/qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/analysis/summary.json`.

Base and best-model decode-confidence distributions also exist for Base,
Vanilla, GC-OPD, Bernoulli, and SuRe:
`results/qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/analysis/`.

These can be used for an adaptation narrative, but only Bernoulli has the full
checkpoint trajectory. A cross-method dynamics claim would require new
matched Vanilla/GC checkpoints.

## 6. Length, truncation, and Pass@k controls

Existing 32,768- and 38,912-token evaluations include accuracy, mean response
length, truncation, and pass-rate curves. The ordering between Vanilla,
GC-OPD, and Bernoulli is broadly stable when the evaluation length is
increased. These results should be used as a confound control rather than the
main mechanism claim.

## 7. Claims supported now

1. Vanilla's sampled-token geometry produces strongly confidence-dependent
   gradient allocation.
2. Bernoulli substantially redistributes gradient mass toward the
   high-confidence region on the same rollouts.
3. The redistribution survives a real optimizer step and global
   gradient-norm matching.
4. High-confidence tokens are not intrinsically useless: historical
   high-confidence-only training produces substantial downstream gains.
5. Bernoulli's relative gain varies across teachers and co-varies
   qualitatively with the available teacher--student correction signal.
6. Longer outputs and truncation do not fully explain the primary result.

## 8. Claims not yet supported cleanly

1. That Bernoulli is better specifically because of high-confidence updates
   under a normalization-matched high-confidence-only intervention.
2. That a teacher-discrepancy statistic reliably predicts Bernoulli's gain
   across model pairs.
3. That Bernoulli improves teacher alignment monotonically throughout
   training relative to Vanilla and GC-OPD.

The new P1 experiment addresses item 1 with identical frozen rollouts,
all-valid-token normalization, and full-model gradient-norm matching at
thresholds 0.5 and 0.9.
