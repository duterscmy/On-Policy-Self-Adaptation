# AIME24 answer-level consistency calibration

Confidence is the modal extracted-answer frequency among repeated samples. ECE uses equal-width bins; intervals are problem-level bootstrap 95% CIs.

| Model | Problems | K | Majority acc. | Mean conf. | ECE | Delta ECE vs Base | Brier | Tie rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 30 | 4 | 16.67% | 46.67% | 30.00% (20.83–40.83) | 0.00 [0.00, 0.00] | 0.1792 | 46.67% |
| Vanilla OPD (step 119) | 30 | 4 | 46.67% | 56.67% | 10.00% (4.17–25.00) | -20.00 [-31.67, -2.50] | 0.1708 | 36.67% |
| Geometry-corrected OPD (step 39) | 30 | 4 | 36.67% | 61.67% | 25.00% (12.50–40.83) | -5.00 [-19.17, 10.83] | 0.2625 | 20.00% |
| Bernoulli OPD (step 39) | 30 | 4 | 50.00% | 61.67% | 11.67% (4.17–27.50) | -18.33 [-30.00, -0.83] | 0.1917 | 23.33% |
| SuRe (step 139) | 30 | 4 | 40.00% | 55.00% | 18.33% (10.00–31.67) | -11.67 [-25.00, 5.00] | 0.1792 | 33.33% |
| PowerOPD alpha=5 update-matched (step 119) | 30 | 4 | 43.33% | 59.17% | 15.83% (7.50–29.17) | -14.17 [-27.50, 2.50] | 0.1729 | 23.33% |

ECE bins: 10. Lower ECE/Brier is better. Delta intervals are paired by problem.

Caveat: consistency confidence is a sampling-based answer-level proxy, not a direct model probability of correctness. Small K makes confidence discrete and increases tie bias.
