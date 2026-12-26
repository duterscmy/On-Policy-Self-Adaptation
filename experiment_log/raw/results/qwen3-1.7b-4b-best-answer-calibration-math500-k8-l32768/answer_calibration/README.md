# math500 answer-level consistency calibration

Confidence is the modal extracted-answer frequency among repeated samples. ECE uses equal-width bins; intervals are problem-level bootstrap 95% CIs.

| Model | Problems | K | Majority acc. | Mean conf. | ECE | Delta ECE vs Base | Brier | Tie rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 500 | 8 | 76.60% | 78.12% | 2.67% (2.62–6.60) | 0.00 [0.00, 0.00] | 0.1067 | 8.60% |
| Vanilla OPD (step 119) | 500 | 8 | 88.40% | 88.00% | 4.80% (3.45–7.20) | 2.13 [-1.80, 3.30] | 0.0659 | 3.20% |
| Geometry-corrected OPD (step 39) | 500 | 8 | 89.60% | 89.55% | 5.15% (3.80–7.25) | 2.48 [-1.45, 3.37] | 0.0518 | 4.20% |
| Bernoulli OPD (step 39) | 500 | 8 | 91.80% | 91.25% | 3.80% (2.50–5.85) | 1.13 [-2.80, 2.00] | 0.0491 | 2.40% |
| Balanced Bernoulli OPD (step 39) | 500 | 8 | 90.80% | 91.20% | 3.40% (2.48–5.55) | 0.72 [-2.95, 1.80] | 0.0472 | 2.80% |
| SuRe (step 139) | 500 | 8 | 87.60% | 88.15% | 6.20% (4.42–8.45) | 3.53 [-0.68, 4.43] | 0.0643 | 3.60% |
| PowerOPD alpha=5 update-matched (step 119) | 500 | 8 | 88.40% | 87.83% | 4.17% (2.80–6.55) | 1.50 [-2.45, 2.68] | 0.0632 | 2.80% |

ECE bins: 10. Lower ECE/Brier is better. Delta intervals are paired by problem.

Caveat: consistency confidence is a sampling-based answer-level proxy, not a direct model probability of correctness. Small K makes confidence discrete and increases tie bias.
