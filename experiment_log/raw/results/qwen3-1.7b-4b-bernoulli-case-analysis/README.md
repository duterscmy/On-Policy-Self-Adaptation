# Bernoulli OPD case analysis — Qwen3-1.7B → Qwen3-4B

## Scope and selection

This analysis reuses the saved AIME24 K=4 rollouts of Base, Vanilla OPD step 119, and Bernoulli OPD step 39. Cases are paired by problem and sample slot; no response was regenerated. Token probabilities are counterfactually rescored on the exact same saved prefixes by Base, Qwen3-4B teacher, Vanilla, and Bernoulli.

- Vanilla-wrong/Bernoulli-correct paired samples: **16**.
- Base-wrong/Bernoulli-correct paired samples: **33**.
- Strong problems where all four Vanilla samples are wrong and Bernoulli has at least one correct sample: **3**.
- Strong problems where all four Base samples are wrong and Bernoulli has at least one correct sample: **12**.

## Case 1: Vanilla is wrong, Bernoulli is correct

**Problem.** Find the least positive `m` such that `m^4+1` is divisible by `p^2`, where `p` is the least prime admitting such a solution. Ground truth: **110**.

Vanilla correctly identifies `p=17`, but follows the residue `a0=2`, lifts it to `155`, and then incorrectly treats that lift as the globally smallest positive solution. The missing step is to compare the lifts of all four roots of `x^4=-1 (mod 17)`.

Bernoulli continues that search: it also considers the residue class `8 (mod 17)`, whose Hensel lift is `110 (mod 289)`, verifies the congruence, and correctly selects 110 rather than 155. This is a useful example because both models know the relevant number theory; the difference is premature commitment versus completing the comparison across candidate roots.

| Item | Vanilla wrong trajectory | Bernoulli correct trajectory |
|---|---:|---:|
| Response tokens | 6,118 | 12,080 |
| Mean chosen-token probability under Vanilla/Bernoulli | — | 0.8697 / 0.8141 |
| Mean EOS probability under Vanilla/Bernoulli on the correct prefix | — | 0.000000 / 0.000000 |
| Prefixes where Bernoulli EOS probability is lower than Vanilla | — | 0.33% |

## Case 2: Base is wrong, Bernoulli is correct

**Problem.** Aya walks 9 km and spends `t` minutes at a coffee shop. Two total-time observations determine `s` and `t`; find the total time at speed `s+1/2`. Ground truth: **204 minutes**.

Base makes the decisive error immediately: it writes `9/s=4`, silently dropping the coffee-shop time from a total-time equation. That gives `s=2.25`; later algebra repeatedly encounters contradictions, but the model retains the initial commitment and ends at 196.

Bernoulli keeps the nuisance variable in both equations, `9/s=4-t/60` and `9/(s+2)=2.4-t/60`, obtains `s=2.5` and `t=24`, and then computes `180+24=204`. Its correct response is 3,020 tokens versus Base's 2,603 tokens: only 417 tokens longer, so the gain here is not explained by extreme verbosity but by preserving and solving the missing variable.

| Item | Base wrong trajectory | Bernoulli correct trajectory |
|---|---:|---:|
| Response tokens | 2,603 | 3,020 |
| Mean chosen-token probability under Vanilla/Bernoulli | — | 0.8482 / 0.7822 |
| Mean EOS probability under Vanilla/Bernoulli on the correct prefix | — | 0.000000 / 0.000000 |
| Prefixes where Bernoulli EOS probability is lower than Vanilla | — | 0.33% |

## Population-level checks over all paired successes

| Paired success set | Pairs | Mean length delta | High-conf teacher-suppression tokens | Vanilla direction agreement | Bernoulli direction agreement | Vanilla mean suppression | Bernoulli mean suppression |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla wrong → Bernoulli correct | 16 | 817.6 | 34988 | 26.00% | 98.33% | 0.00649 | 0.05842 |
| Base wrong → Bernoulli correct | 33 | 8060.6 | 69387 | 25.90% | 98.60% | 0.00574 | 0.05838 |

## Connection to the loss design

Across ordinary AIME24 generations, the share of sampled tokens with confidence at least 0.9 falls from **90.24%** for Base and **86.28%** for Vanilla to **74.28%** for Bernoulli. Mean response length rises from 4882 (Base) and 12883 (Vanilla) to 21013 tokens (Bernoulli), while sample accuracy rises to 40.00% versus 36.67% and 14.17%.

On identical fixed Base rollouts, **86.95%** of non-EOS tokens lie in the `p_base in [0.9,1.0]` bin. Yet this bin receives only **1.84%** of the Vanilla theoretical gradient-proxy mass, compared with **33.34%** for Bernoulli. This is the cleanest connection to the objective: Vanilla multiplies the log-ratio correction by `(1-p_S)`, whereas Bernoulli uses `p_S-p_T`, so confident commitments are no longer nearly gradient-invisible.

## Interpretation guardrails

- A high-confidence token is not automatically an erroneous token. Most are syntax, common reasoning glue, or correct deterministic continuations.
- Teacher disagreement supplies a correction direction, not a proof that the teacher is correct at every token.
- Longer reasoning is not by itself the mechanism. The paired successes include both longer and shorter Bernoulli responses; the stronger claim is that Bernoulli reduces premature local commitment and reallocates probability toward alternative continuations.
- The same-prefix probability and EOS comparisons are mechanistic evidence, but the case selection is post hoc. They should be presented as qualitative support, not as an unbiased estimate of causal effect size.
- Aggregate fixed-rollout results do not show uniformly better teacher alignment for every high-confidence token. The defensible conclusion is selective correction, not global teacher imitation.

## Artifacts

- `candidate_pairs.csv` / `candidate_pairs.json`: all paired textual cases.
- `population/population_case_metrics.csv`: per-case same-prefix statistics.
- `population/population_ranked_token_events.csv`: ranked token events across all paired successes.
- `mechanism/selected_token_metrics.csv`: every token for the four selected wrong/correct trajectories.
- `mechanism/ranked_token_events.csv`: high-confidence suppression, correct-token preference, and EOS-suppression events.
