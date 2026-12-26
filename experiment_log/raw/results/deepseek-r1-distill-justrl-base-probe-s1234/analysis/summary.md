# Student / teacher probability and advantage probe

- Student: `DeepSeek-R1-Distill-Qwen-1.5B`
- Teacher: `JustRL-DeepSeek-1.5B`
- Fixed student-generated trajectories: 120
- Scored response tokens: 1408577
- Rollout accuracy: 0.291667

| quantity | mean | median | p05 | p95 | min | max |
|---|---:|---:|---:|---:|---:|---:|
| student_probability | 0.677729 | 0.879258 | 0.0173175 | 0.999996 | 1.30991e-08 | 1 |
| absolute_probability_gap | 0.0620568 | 0.0186234 | 2.86101e-06 | 0.264145 | 0 | 0.999843 |
| relative_probability_gap | 0.244281 | 0.0539402 | 3.09944e-06 | 0.884167 | 0 | 257.764 |
| token_advantage | -0.134403 | -0.000100962 | -1.18678 | 0.490034 | -16.1735 | 5.55592 |
| sequence_mean_advantage | -0.128288 | -0.128948 | -0.170708 | -0.0875334 | -0.230806 | -0.0684056 |
| sequence_sum_advantage | -1577.65 | -1718.17 | -2589.78 | -351.146 | -3430.47 | -212.944 |

- Teacher-higher token fraction: 0.456214
- Student-higher token fraction: 0.537936
- Relative gap is `|pT-pS| / max(pS, 1e-12)`; its plot uses `log10(1+gap)`.
- Sequence mean/sum use response tokens only and do not length-normalize the sum.

The `analysis/` directory contains six SVG figures, `summary.json`, and `per_sequence_statistics.csv`.
