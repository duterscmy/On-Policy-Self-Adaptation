# Matched-prefix commitment rollout results

## Setup

- Problem: AIME24 p19; ground-truth answer `468`.
- Checkpoint: Bernoulli OPD step 39.
- Sampling: temperature 0.7, top-p 0.8, top-k 20.
- Maximum continuation length: 32,768 tokens.
- Seeds: 8200--8327 (128 samples at each cut).
- Every continuation uses the exact saved Base response prefix up to the cut.

## Outcomes

| Cut | Erroneous state immediately before continuation | Bernoulli correct | Vanilla one-seed control |
|---|---|---:|---|
| response position 1192 (Step 7) | accepted `IA^2 = IO^2 + OA^2` | 28/128 (21.875%) | seed 8200: wrong, answer `138` |
| response position 1371 (Step 8) | accepted `IA^2=302`, `IA=sqrt(302)` | 20/128 (15.625%) | seed 8200: wrong, answer `312` |
| response position 1625 (Step 9) | accepted `b^2+c^2-a^2=7248` | 0/128 | seed 8200: wrong, answer `3624` |

The Bernoulli length-limit counts were 26/128, 38/128, and 67/128 for
Steps 7, 8, and 9 respectively.

## Genuine path correction

The correct results are not merely answer-extraction accidents. For example,
Step 7 seed 8319 changes the inherited wrong Pythagorean relation to

```text
IA^2 + IO^2 = OA^2
```

then obtains

```text
OI^2 = R^2 - 2Rr = 13
IA^2 = 169 - 13 = 156
cos A = 7/13
bc = 468
```

It stops normally after 5,534 generated tokens. Step 8 seed 8230 similarly
recognizes the contradiction with the inherited `IO^2=133`, corrects to
`OI^2=13` and `IA^2=156`, obtains `cos A=7/13`, and ends at `bc=468`.

Across the rewarded rollouts:

| Correct-path marker | Step 7 (28 correct) | Step 8 (20 correct) |
|---|---:|---:|
| explicitly contains `IA^2 + IO^2 = OA^2` | 9 | 15 |
| explicitly contains `IA^2 = 156` | 22 | 15 |
| explicitly contains `cos A = 7/13` | 17 | 13 |
| explicitly contains `bc = 468` | 28 | 20 |

## Correct seeds

- Step 7: 8201, 8209, 8210, 8213, 8219, 8221, 8223, 8227, 8234,
  8235, 8247, 8250, 8253, 8255, 8257, 8261, 8268, 8274, 8275, 8276,
  8289, 8292, 8298, 8307, 8308, 8310, 8314, 8319.
- Step 8: 8201, 8207, 8214, 8216, 8219, 8225, 8230, 8234, 8249,
  8260, 8267, 8269, 8272, 8273, 8274, 8289, 8299, 8301, 8314, 8322.
- Step 9: none.

## Interpretation

The same-prefix intervention identifies a recovery window. Bernoulli can still
repair the reasoning after the first false relation, and even after the false
`IA^2=302` result, but no sampled continuation recovers after the downstream
`7248` relation has been accepted. The single Vanilla samples are controls, not
an estimate of Vanilla's success probability; a matched 128-seed Vanilla run is
required for a statistical method comparison.
