# Vanilla vs Bernoulli rollout-policy closeness

Positive teacher-relative log-likelihood means the generated trajectory is more likely under the 4B teacher than under the initial 1.7B student.

| Method | AIME24 accuracy | Mean length | Truncation | Teacher-relative LL | 95% prompt-bootstrap CI | Teacher-preferred rollouts |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 36.67% | 12883 | 13.33% | -0.18465 | [-0.19830, -0.17218] | 0.00% |
| Bernoulli OPD | 40.00% | 21013 | 28.33% | -0.29322 | [-0.31067, -0.27587] | 0.00% |

Interpretation guardrail: Bernoulli OPD is designed to redistribute token-level learning signal. It need not minimize global distance to the teacher; confidence-stratified teacher-direction movement is the mechanism-facing test.
