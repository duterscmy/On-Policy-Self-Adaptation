# OPSA / OPD experiment results registry

This file is generated from `experiment_results.json`. Accuracy columns are Avg@k. 
AIME24 selects the best checkpoint; AIME25/HMMT25 are existing evaluations only.
A dash means that checkpoint has not been evaluated on that benchmark.

| experiment | seed | curve k | best step | best AIME24 | best AIME25 | best HMMT25 | last step | last AIME25 | last HMMT25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla OPD (run 1) | 1234 | 32 | 119 | 33.96% | 21.77% | 15.00% | 259 | — | — |
| Vanilla OPD (run 2) | 1235 | 32 | 79 | 35.42% | 21.77% | 15.21% | 179 | — | — |
| Geometry-corrected OPD | 1234 | 32 | 39 | 38.02% | 27.60% | 18.96% | 359 | — | — |
| Geometry-corrected OPD + pS>0.5 | 1234 | 32 | 159 | 38.44% | 25.73% | 16.77% | 259 | — | — |
| Vanilla OPD + pS>0.5 | 1234 | 32 | 139 | 37.60% | 28.33% | 16.98% | 199 | — | — |
| Bernoulli OPD (seed 1234) | 1234 | 32 | 39 | 39.58% | 33.02% | 19.90% | 319 | — | — |
| Weighted OPD (alpha=0.5) | 1234 | 32 | 79 | 35.00% | 24.17% | 15.31% | 319 | — | — |
| Bernoulli OPD (seed 5678) | 5678 | 32 | 39 | 40.73% | 33.33% | 18.54% | 199 | — | — |
| Clipped Bernoulli OPD (clip=0.1) | 1234 | 32 | 39 | 38.54% | 30.00% | 18.33% | 199 | — | — |
| Power-log OPD (alpha=0.5) | 1234 | 32 | 39 | 40.31% | 32.71% | 19.27% | 199 | — | — |
| Power-log OPD (alpha=2) | 1234 | 32 | 39 | 40.42% | 32.81% | 19.17% | 199 | — | — |

## Updating

Add a new production run to `EXPERIMENTS` in `scripts/build_opsa_experiment_registry.py`, then run the builder on a compute node. The builder reads logs only; it never launches evaluation.
