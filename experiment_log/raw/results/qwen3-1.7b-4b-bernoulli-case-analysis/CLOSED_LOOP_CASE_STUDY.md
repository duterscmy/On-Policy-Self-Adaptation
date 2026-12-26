# Bernoulli OPD closed-loop case study

## Result

This AIME24 example is **not** a complete same-prefix closed loop under the strict
criterion. It gives strong evidence for the gradient-geometry and checkpoint-
probability parts of the hypothesis, but an exact-prefix continuation intervention
rejects the stronger path-rerouting claim:

- Base is wrong: `7248`.
- Vanilla OPD is wrong: `78`.
- Bernoulli OPD is correct: `468`.
- Base first enters the wrong path through two explicit geometry errors.
- At the point where Base accepts that path and starts its final answer, Base assigns nearly unit probability to the commitment tokens.
- Vanilla's sampled-logit suppression signal is 500--1000 times smaller than Bernoulli's on the strongest commitment tokens.
- Under exactly the same Base prefix, the Vanilla checkpoint still strongly favors committing to the wrong answer, while the Bernoulli checkpoint strongly suppresses that action.
- However, when the common Base prefix already contains the false derivation and
  `bc=7248`, Bernoulli obtains `0/16` correct continuations at temperature `0.7`.
  Lowering the finalization-token probabilities makes it reconsider, but does not
  repair the earlier mathematical state.
- Bernoulli's independently generated rollout from the clean prompt is correct
  (`468`), but that is not evidence that it can recover from this contaminated
  Base prefix.

The evidence is strongest for the **decision to delay finalizing the erroneous
chain**, not for successfully changing to the correct path. Once the forced prefix
already contains `bc = 7248`, the teacher also assigns high probability to the
digits that repeat `7248`; those digits are therefore not valid evidence for the
proposed mechanism.

## Case

Prompt:

> Let triangle ABC have incenter I and circumcenter O with IA perpendicular to OI, circumradius 13, and inradius 6. Find AB times AC.

Ground truth: `468`.

The matched saved samples are all sample index 38:

| Checkpoint | Reward | Final answer | Response tokens |
|---|---:|---:|---:|
| Base Qwen3-1.7B | 0 | 7248 | 3,683 |
| Vanilla OPD step 119 | 0 | 78 | 20,530 |
| Bernoulli OPD step 39 | 1 | 468 | 25,398 |

## Where Base goes wrong

Base makes two decisive errors:

1. It writes `OI = sqrt(R^2-r^2) = sqrt(133)`. Euler's identity is instead
   `OI^2 = R(R-2r) = 13`.
2. Because the right angle in triangle AIO is at I, OA is the hypotenuse. Base reverses the Pythagorean relation and writes `IA^2 = IO^2 + OA^2 = 302`. The correct relation is
   `OA^2 = OI^2 + IA^2`, hence `IA^2 = 169-13 = 156`.

These errors lead Base to the unsupported chain `b^2+c^2-a^2=7248`, then to guess `bc=7248`.

Vanilla does not reproduce exactly the same derivation in its free rollout, but it also fails: after a long derivation it invokes an unsupported “known result” and answers `13*6=78`.

Bernoulli's free rollout uses `OI^2=R^2-2Rr=13`, obtains `IA^2=156`, derives `cos A=7/13`, and solves the remaining side equations to obtain `bc=468`.

## Same-prefix definitions

Every probability below is teacher-forced on the exact saved Base token sequence. Thus all four models receive byte-for-byte identical prefixes.

Let `pB` be the Base probability and `pT` the teacher probability of the sampled Base token. For a teacher-opposed token:

- Vanilla OPD suppression magnitude is
  `(log pB - log pT) * (1-pB)`.
- Bernoulli OPD suppression magnitude is
  `pB-pT`.

These are exact sampled-token logit-gradient signals of the two objectives at the Base/teacher probabilities. They are not reconstructed optimizer-step gradients from the historical training minibatch.

## Six-link audit

The causal decision is: after deriving `bc=7248`, should the model accept the chain and enter a final-answer block, or continue/reconsider? The following tokens are on the Base path immediately after the wrong value has been asserted.

| Position | Sampled token / role | pB | pT | Vanilla suppression | Bernoulli suppression | Bern/Van ratio | p after Vanilla | p after Bernoulli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3665 | `###` — start final-answer section | 0.998836 | 0.323952 | 0.001310 | 0.674884 | 515x | 0.869041 | 0.124493 |
| 3669 | ` Answer` — commit to final answer | 0.999191 | 0.718393 | 0.000267 | 0.280798 | 1052x | 0.939174 | 0.277439 |
| 3671 | `$$` — open displayed final answer | 0.999991 | 0.986502 | 0.000000121 | 0.013489 | 111,092x | 0.984451 | 0.161366 |

The first five links are supported, but the sixth is falsified at this cut:

1. **The path is wrong.** The prefix contains two false geometry identities and has already asserted `bc=7248`.
2. **Base is highly confident in accepting/finalizing it.** The three path-commitment probabilities are 0.9988--0.99999.
3. **Vanilla allocates very little suppressive signal.** The `1-pB` factor reduces the signals to 0.00131, 0.000267, and 1.21e-7.
4. **Vanilla training leaves the same-prefix path attractive.** Its probabilities remain 0.869, 0.939, and 0.984; its free rollout is also wrong.
5. **Bernoulli allocates much larger suppressive signal.** The corresponding values are 0.675, 0.281, and 0.0135, giving 515x--111,092x ratios.
6. **Bernoulli suppresses the same-prefix commitment, but does not recover the
   correct path from here.** The probabilities fall to 0.124, 0.277, and 0.161,
   yet exact-prefix temperature sampling gives `0/16` correct continuations.

The cleanest single token for the geometry effect is position 3669, ` Answer`:
Base 0.9992, Vanilla 0.9392, Bernoulli 0.2774, with a 1052x gradient-signal
ratio. Position 3665 supplies an even lower Bernoulli probability (0.1245) and
a 515x ratio. Neither token is sufficient evidence of correct rerouting.

## Exact-prefix continuation intervention

The intervention cuts the saved Base response at token position 3665, immediately
before `###`. Consequently every model receives the same prefix, including the
two false geometry identities, the downstream derivation, and the assertion
`bc=7248`. Decoding uses temperature sampling rather than greedy continuation:

| Setting | Value |
|---|---:|
| temperature | 0.7 |
| top-p | 0.8 |
| top-k | 20 |
| maximum new tokens | 8192 |
| Bernoulli seeds | 5200--5215 |

Bernoulli's result is `0/16` correct. Eight continuations extract `7248`, one
extracts `3624`, and seven reach the token limit without an extractable final
answer. Several continuations explicitly question whether `7248` is too large,
but they continue reasoning from the already-poisoned premises and fail to reach
`468`. Thus the reduced finalization probability causes hesitation/reconsideration,
not demonstrated correction.

The Vanilla run uses the identical cut, sampler settings, and seeds; its outcome
will be added below after Slurm job `5110576` completes. This control can quantify
whether Bernoulli delays commitment more than Vanilla, but it cannot turn a
`0/16` Bernoulli result into the requested positive closed-loop example.

Three additional matched-prefix interventions were briefly submitted, then
cancelled after the prerequisite teacher-forced token audit showed that the
proposed cut positions were not all valid high-confidence-error boundaries:

| Cancelled Slurm array | Cut | Audit result |
|---:|---:|---|
| 5111578 | 1094 | rejected: `There` has Base probability 0.214 and Teacher probability 0.789 |
| 5111595 | 1126 | rejected: the first equation's causal content tokens are not high-confidence |
| 5111638 | 1278 | shifted: `IO` is not itself the erroneous operator; the first clean divergence is `^` at 1284 |

The valid early candidates from this audit are the repeated wrong-Pythagorean
completion `OA` at position 1235 and the wrong-Euler operator `^` at position
1284. Continuation jobs should only be launched after deciding whether their
already-high Bernoulli-checkpoint probabilities (0.983 and 0.972) disqualify them
from the strict six-link criterion.

## What the formula tokens show—and do not show

The erroneous formula itself also exhibits the geometry effect, but Bernoulli does not drive every individual symbol to a low probability under the forced Base prefix:

| Position | Token in wrong formula | pB | pT | Vanilla suppression | Bernoulli suppression | Ratio | p after Vanilla | p after Bernoulli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1284 | `^` in `R^2-r^2` | 0.985668 | 0.047426 | 0.043485 | 0.938242 | 21.6x | 0.997514 | 0.971650 |
| 1290 | `}` ending `R^2-r^2` | 0.985608 | 0.017979 | 0.057625 | 0.967630 | 16.8x | 0.986688 | 0.908068 |
| 1235 | ` OA` in the reversed `IA^2=IO^2+OA^2` | 0.999182 | 0.775836 | 0.000207 | 0.223346 | 1079x | 0.999950 | 0.982645 |

Thus these content tokens establish that Base is confident, the teacher opposes
them, and Vanilla's geometry can drastically suppress their signal. But they do
**not** satisfy the requested sixth condition because their Bernoulli same-prefix
probabilities remain high. The later path-commitment boundary has low Bernoulli
probabilities, but the continuation intervention shows that it still does not
provide correct rerouting.

## Rejected apparent case: problem 2

Problem 2 also has Base wrong, Vanilla wrong, and Bernoulli correct (`110`). It should not be presented as a clean geometry case. Base's decisive arithmetic claim is that `174*289=50626`, leading it to accept `15` as a solution. Under that exact prefix, both Base and teacher assign essentially unit probability to the erroneous arithmetic continuation. There is no teacher-opposed signal for the exact error, so the failure cannot honestly be attributed to Vanilla's `1-p` suppression.

This negative control is useful: outcome differences alone are insufficient; the teacher must actually oppose the causal token under the matched prefix.

## Artifacts

- Full per-token table: `closed_loop_v2/all_token_metrics.csv`
- Ranked candidates: `closed_loop_v2/ranked_closed_loop_candidates.csv`
- Model/trajectory manifest: `closed_loop_v2/summary.json`
- Per-model matched-prefix score tensors and metadata: `closed_loop_scores_v2/`
- Exact-prefix Bernoulli continuations: `p19_finalization_sampling/bernoulli.json`

## Interpretation boundary

This is a tightly matched post-hoc mechanism case study plus a same-prefix decoding
intervention. It establishes objective-level gradient geometry and same-prefix
checkpoint changes. It does **not** establish a correct same-prefix path change at
the finalization boundary. A valid positive example must cut before a causal wrong
content token and show that Bernoulli, but not Vanilla, changes that token/path and
reaches the correct answer under matched-prefix sampling.
