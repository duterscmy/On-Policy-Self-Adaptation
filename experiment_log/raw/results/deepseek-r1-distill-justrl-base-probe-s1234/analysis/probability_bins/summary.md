# Student-probability-binned OPD probe

- Student: `DeepSeek-R1-Distill-Qwen-1.5B`
- Teacher: `JustRL-DeepSeek-1.5B`
- Fixed student-generated trajectories: 120
- Paired response tokens: 1408577

| pS bin | token share (%) | mean(pT-pS) | mean abs(log pT-log pS) | mean gradient proxy | gradient mass (%) |
|---|---:|---:|---:|---:|---:|
| 0.0-0.1 | 12.7611 | 0.004693 | 0.902123 | 0.873875 | 53.8036 |
| 0.1-0.2 | 5.9720 | 0.005760 | 0.674471 | 0.576007 | 16.5966 |
| 0.2-0.3 | 4.8464 | -0.002873 | 0.579071 | 0.435718 | 10.1882 |
| 0.3-0.4 | 4.2884 | -0.017399 | 0.505822 | 0.329705 | 6.8218 |
| 0.4-0.5 | 4.1161 | -0.030345 | 0.434772 | 0.239557 | 4.7573 |
| 0.5-0.6 | 4.0467 | -0.044761 | 0.369695 | 0.166580 | 3.2524 |
| 0.6-0.7 | 4.2487 | -0.053803 | 0.301482 | 0.105875 | 2.1703 |
| 0.7-0.8 | 4.9526 | -0.061446 | 0.234013 | 0.058754 | 1.4039 |
| 0.8-0.9 | 6.3418 | -0.060708 | 0.163364 | 0.024596 | 0.7526 |
| 0.9-1.0 | 48.4262 | -0.013217 | 0.022833 | 0.001084 | 0.2533 |

The five SVG files reproduce the original probability-bin analysis; all plots use the same ten pS bins.
