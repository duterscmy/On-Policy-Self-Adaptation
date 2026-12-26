# Multi-method rollout-policy closeness

Positive teacher-relative log-likelihood means the generated trajectory is more likely under the 4B teacher than under the initial 1.7B student.

| Method | AIME24 accuracy | Mean length | Truncation | Teacher-relative LL | 95% prompt-bootstrap CI | Teacher-preferred rollouts |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 36.67% | 12883 | 13.33% | -0.18465 | [-0.19830, -0.17218] | 0.00% |
| Geometry-corrected OPD | 33.33% | 20558 | 37.50% | -0.25400 | [-0.26946, -0.23807] | 0.00% |
| Bernoulli OPD | 40.00% | 21013 | 28.33% | -0.29322 | [-0.31067, -0.27587] | 0.00% |
| SuRe | 33.33% | 12735 | 15.83% | -0.16660 | [-0.17910, -0.15436] | 0.00% |
| PowerOPD (alpha=5, update-matched) | 35.00% | 12972 | 6.67% | -0.21689 | [-0.22972, -0.20298] | 0.00% |

Interpretation guardrail: an objective can redistribute token-level learning signal without minimizing global distance to the teacher. Confidence-stratified teacher-direction movement is the more mechanism-facing test.
