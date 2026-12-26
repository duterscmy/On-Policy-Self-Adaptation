# Multi-method rollout-policy closeness

Positive teacher-relative log-likelihood means the generated trajectory is more likely under the 4B teacher than under the initial 1.7B student.

| Method | AIME24 accuracy | Mean length | Truncation | Teacher-relative LL | 95% prompt-bootstrap CI | Teacher-preferred rollouts |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 12.50% | 5137 | 5.83% | -0.33605 | [-0.36331, -0.30809] | 0.00% |
| Geometry-corrected OPD | 12.50% | 5137 | 5.83% | -0.33605 | [-0.36331, -0.30809] | 0.00% |
| Bernoulli OPD | 12.50% | 5137 | 5.83% | -0.33605 | [-0.36331, -0.30809] | 0.00% |
| SuRe | 12.50% | 5137 | 5.83% | -0.33605 | [-0.36331, -0.30809] | 0.00% |
| PowerOPD (alpha=5, update-matched) | 12.50% | 5137 | 5.83% | -0.33605 | [-0.36331, -0.30809] | 0.00% |

Interpretation guardrail: an objective can redistribute token-level learning signal without minimizing global distance to the teacher. Confidence-stratified teacher-direction movement is the more mechanism-facing test.
