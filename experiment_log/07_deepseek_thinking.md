# 07 thinking 设置：DeepSeek-R1-Distill-Qwen-1.5B 学生（2026-10-20 至 10-29）

原生 thinking，seed 1234，评测上限 32,768（发布版写的是 32,168）。训练中的 AIME24 是 Avg@16。
来源：`raw/results/experiment_results_deepseek_to_deepseek7b.json`、`raw/results/experiment_results_deepseek_to_skywork7b.json`。
论文主表里这两组的五项结果见 09 号文件。

## 7.1 老师 DeepSeek-R1-Distill-Qwen-7B

| 实验 | seed | 最佳 step | 最佳 AIME24 | 最后 step | 最佳点其他评测 |
|---|---:|---:|---:|---:|---|
| Vanilla OPD | 1234 | 99 | 32.29 | 359 | 无记录 |
| SuRe | 1234 | 179 | 30.63 | 239 | 无记录 |
| PowerOPD (alpha=5) | 1234 | 159 | 31.46 | 259 | 无记录 |
| Geometry-corrected OPD | 1234 | 159 | 31.67 | 239 | 无记录 |
| Bernoulli OPD | 1234 | 299 | 33.96 | 399 | 无记录 |
| Balanced Bernoulli OPD | 1234 | 99 | 32.50 | 199 | 无记录 |

- 登记文件里没有这组最佳 checkpoint 的五项评测数字，论文表里的那一行无法从本地复核。
- Bernoulli 的最佳点在 step 299（共训练到 399），超过了统一的 200 步预算；其他方法训练了 200–360 步。
  论文表里用的是哪个 checkpoint 没有记录。
- 六种方法的 AIME24 都在 26%–34% 之间波动，step 0 就有 26%–32%（同一初始模型的评测波动），差别在噪声范围内。
- 梯度分配（1,203,112 token）：pS>0.9 的 token 占 48.18%；这一箱拿到的质量为 Vanilla 0.27%、SuRe 0.15%、
  PowerOPD 10.71%、GC 4.08%、Bernoulli 14.39%、Balanced 12.09%。

完整曲线：

#### Vanilla OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "vanilla", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 400, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 26.46 | 70.00 | 16,975 | 15,648 | 15.00 |
| 19 | 29.38 | 66.67 | 17,299 | 14,906 | 19.17 |
| 39 | 29.17 | 73.33 | 17,613 | 15,552 | 21.46 |
| 59 | 29.58 | 70.00 | 17,605 | 15,922 | 20.00 |
| 79 | 27.08 | 63.33 | 18,053 | 16,798 | 19.38 |
| 99 | 32.29 | 73.33 | 17,360 | 15,116 | 19.38 |
| 119 | 29.79 | 66.67 | 17,599 | 15,882 | 17.92 |
| 139 | 31.04 | 66.67 | 17,302 | 15,554 | 18.54 |
| 159 | 28.75 | 63.33 | 17,709 | 15,752 | 20.21 |
| 179 | 29.79 | 70.00 | 17,176 | 15,180 | 18.54 |
| 199 | 30.83 | 70.00 | 16,946 | 14,970 | 18.54 |
| 219 | 29.38 | 63.33 | 16,622 | 14,856 | 16.46 |
| 239 | 28.54 | 70.00 | 16,952 | 15,160 | 16.25 |
| 259 | 31.04 | 76.67 | 16,934 | 15,018 | 18.75 |
| 279 | 30.21 | 70.00 | 16,773 | 14,233 | 17.71 |
| 299 | 28.33 | 70.00 | 16,918 | 14,372 | 18.33 |
| 319 | 29.79 | 76.67 | 17,284 | 15,161 | 18.96 |
| 339 | 31.46 | 73.33 | 16,944 | 15,162 | 15.83 |
| 359 | 30.83 | 73.33 | 16,854 | 14,538 | 18.54 |

#### SuRe

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-sure-a1-thinking-100-s1234-avg16`
- 配置：`{"opd_loss_type": "sure", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 260, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 28.75 | 76.67 | 17,117 | 15,870 | 16.67 |
| 19 | 26.46 | 76.67 | 17,686 | 16,340 | 19.17 |
| 39 | 26.67 | 76.67 | 18,296 | 17,053 | 22.71 |
| 59 | 29.79 | 70.00 | 17,742 | 16,118 | 19.38 |
| 79 | 30.63 | 76.67 | 17,448 | 15,654 | 21.25 |
| 99 | 28.33 | 66.67 | 17,155 | 15,378 | 17.50 |
| 119 | 29.17 | 70.00 | 17,086 | 15,357 | 17.29 |
| 139 | 30.00 | 70.00 | 17,800 | 15,833 | 21.88 |
| 159 | 28.96 | 73.33 | 17,515 | 15,808 | 19.79 |
| 179 | 30.63 | 66.67 | 17,965 | 16,228 | 23.75 |
| 199 | 28.33 | 66.67 | 18,225 | 16,568 | 21.67 |
| 219 | 29.58 | 66.67 | 17,320 | 15,594 | 18.54 |
| 239 | 29.17 | 66.67 | 17,592 | 16,333 | 20.21 |

#### PowerOPD (alpha=5)

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-power-a5-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "power_opd", "opd_token_filter": "all", "opd_power_alpha": 5.0, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 260, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 28.54 | 73.33 | 16,701 | 14,878 | 15.42 |
| 19 | 29.38 | 73.33 | 17,011 | 16,067 | 13.75 |
| 39 | 28.96 | 66.67 | 17,953 | 16,420 | 17.92 |
| 59 | 31.25 | 73.33 | 17,473 | 15,512 | 19.17 |
| 79 | 27.29 | 66.67 | 17,472 | 16,041 | 18.75 |
| 99 | 29.58 | 70.00 | 16,706 | 15,409 | 16.04 |
| 119 | 31.46 | 76.67 | 17,173 | 15,082 | 18.54 |
| 139 | 30.83 | 60.00 | 17,037 | 15,396 | 18.54 |
| 159 | 31.46 | 70.00 | 16,666 | 14,450 | 15.21 |
| 179 | 30.42 | 70.00 | 16,867 | 15,320 | 16.04 |
| 199 | 26.67 | 66.67 | 17,357 | 16,097 | 20.00 |
| 219 | 27.92 | 66.67 | 16,918 | 15,501 | 15.21 |
| 239 | 27.71 | 63.33 | 17,041 | 15,488 | 17.29 |

#### Geometry-corrected OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-geometry-thinking-100-s1234-avg16`
- 配置：`{"opd_loss_type": "geometry_corrected", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 260, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 28.54 | 73.33 | 16,701 | 15,446 | 16.46 |
| 19 | 29.79 | 73.33 | 17,602 | 16,081 | 18.12 |
| 39 | 29.58 | 66.67 | 17,393 | 15,742 | 19.38 |
| 59 | 30.21 | 70.00 | 17,598 | 16,340 | 17.08 |
| 79 | 30.83 | 70.00 | 17,379 | 15,195 | 17.08 |
| 99 | 28.96 | 66.67 | 17,095 | 15,768 | 17.29 |
| 119 | 30.83 | 70.00 | 17,059 | 15,284 | 16.25 |
| 139 | 27.71 | 73.33 | 17,358 | 15,810 | 17.50 |
| 159 | 31.67 | 66.67 | 16,739 | 14,776 | 16.67 |
| 179 | 31.25 | 70.00 | 17,054 | 15,286 | 16.67 |
| 199 | 28.96 | 70.00 | 17,130 | 15,150 | 17.29 |
| 219 | 31.04 | 76.67 | 16,583 | 14,422 | 15.00 |

#### Bernoulli OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "bernoulli", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 400, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 31.67 | 76.67 | 16,184 | 14,757 | 13.33 |
| 19 | 27.71 | 73.33 | 16,871 | 14,941 | 14.79 |
| 39 | 31.04 | 66.67 | 15,864 | 14,406 | 11.88 |
| 59 | 29.79 | 66.67 | 17,015 | 15,162 | 15.83 |
| 79 | 28.33 | 66.67 | 16,607 | 14,790 | 14.58 |
| 99 | 28.96 | 76.67 | 16,502 | 14,804 | 13.75 |
| 119 | 30.21 | 76.67 | 16,244 | 14,456 | 12.29 |
| 139 | 31.25 | 63.33 | 16,396 | 14,846 | 12.29 |
| 159 | 31.46 | 70.00 | 16,141 | 15,125 | 12.71 |
| 179 | 31.04 | 73.33 | 16,380 | 14,326 | 13.54 |
| 199 | 33.12 | 66.67 | 16,293 | 14,476 | 12.71 |
| 219 | 31.25 | 70.00 | 15,961 | 14,219 | 12.08 |
| 239 | 31.87 | 70.00 | 16,306 | 14,204 | 13.12 |
| 259 | 28.54 | 73.33 | 16,018 | 14,613 | 9.58 |
| 279 | 31.87 | 70.00 | 15,919 | 13,901 | 12.71 |
| 299 | 33.96 | 70.00 | 15,937 | 14,882 | 11.46 |
| 319 | 31.87 | 76.67 | 16,096 | 15,202 | 11.04 |
| 339 | 29.79 | 66.67 | 16,258 | 14,592 | 11.46 |
| 359 | 30.42 | 70.00 | 15,875 | 14,515 | 8.96 |
| 379 | 30.63 | 73.33 | 15,833 | 14,206 | 8.96 |
| 399 | 31.25 | 76.67 | 16,124 | 14,538 | 12.71 |

#### Balanced Bernoulli OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-balanced-bernoulli-a0p5-b10-w5-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "balanced_bernoulli", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 31.46 | 76.67 | 17,088 | 15,714 | 17.08 |
| 19 | 28.33 | 73.33 | 17,104 | 15,588 | 15.21 |
| 39 | 30.63 | 66.67 | 16,704 | 14,968 | 15.21 |
| 59 | 31.87 | 66.67 | 16,324 | 14,310 | 12.92 |
| 79 | 31.46 | 76.67 | 15,999 | 14,091 | 11.67 |
| 99 | 32.50 | 70.00 | 16,286 | 14,492 | 13.33 |
| 119 | 30.42 | 70.00 | 16,493 | 14,709 | 12.92 |
| 139 | 29.17 | 66.67 | 16,486 | 14,994 | 13.54 |
| 159 | 30.83 | 73.33 | 16,526 | 15,556 | 13.75 |
| 179 | 30.83 | 73.33 | 16,373 | 14,332 | 13.96 |
| 199 | 30.63 | 70.00 | 16,778 | 15,152 | 15.00 |


## 7.2 老师 Skywork-OR1-Math-7B

| 实验 | seed | 最佳 step | 最佳 AIME24 | 最后 step | 最佳点其他评测 |
|---|---:|---:|---:|---:|---|
| Vanilla OPD | 1234 | 159 | 38.12 | 199 | aime24 35.00（Avg@32，长度 18,546，截断 23.54）；aime25 27.60（Avg@32，长度 17,802，截断 19.48）；hmmt25 16.46（Avg@32，长度 20,969，截断 29.17） |
| SuRe | 1234 | 119 | 36.25 | 199 | aime24 33.33（Avg@32，长度 19,496，截断 30.10）；aime25 27.19（Avg@32，长度 18,860，截断 25.21）；hmmt25 16.77（Avg@32，长度 21,799，截断 34.90） |
| PowerOPD (alpha=5) | 1234 | 159 | 37.50 | 199 | aime24 34.90（Avg@32，长度 18,492，截断 24.06）；aime25 27.40（Avg@32，长度 17,557，截断 18.54）；hmmt25 16.46（Avg@32，长度 20,482，截断 27.29） |
| Geometry-corrected OPD | 1234 | 179 | 39.17 | 199 | aime24 38.12（Avg@32，长度 17,273，截断 15.83）；aime25 27.19（Avg@32，长度 17,048，截断 14.27）；hmmt25 17.50（Avg@32，长度 19,928，截断 22.40） |
| Bernoulli OPD | 1234 | 199 | 38.54 | 199 | aime24 40.42（Avg@32，长度 16,331，截断 10.31）；aime25 26.88（Avg@32，长度 16,044，截断 7.29）；hmmt25 17.71（Avg@32，长度 18,688，截断 14.58） |
| Balanced Bernoulli OPD | 1234 | 199 | 38.96 | 199 | aime24 37.50（Avg@32，长度 16,854，截断 11.88）；aime25 27.50（Avg@32，长度 16,242，截断 8.65）；hmmt25 17.08（Avg@32，长度 18,568，截断 12.92） |

Balanced Bernoulli 的最佳点 Avg@32：AIME24 37.50、AIME25 27.50、HMMT25 17.08。

完整曲线：

#### Vanilla OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-vanilla-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "vanilla", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 26.67 | 66.67 | 16,726 | 15,210 | 16.04 |
| 19 | 31.46 | 70.00 | 18,339 | 17,242 | 20.62 |
| 39 | 28.75 | 70.00 | 23,411 | 32,768 | 51.04 |
| 59 | 30.63 | 70.00 | 21,415 | 20,436 | 36.88 |
| 79 | 33.96 | 70.00 | 19,836 | 17,930 | 30.21 |
| 99 | 32.71 | 73.33 | 19,760 | 17,343 | 29.17 |
| 119 | 36.04 | 76.67 | 18,747 | 16,265 | 26.67 |
| 139 | 33.54 | 70.00 | 19,406 | 17,794 | 28.75 |
| 159 | 38.12 | 70.00 | 18,313 | 15,853 | 23.33 |
| 179 | 37.08 | 76.67 | 19,208 | 16,672 | 28.12 |
| 199 | 36.67 | 76.67 | 18,574 | 15,818 | 25.00 |

#### SuRe

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-sure-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "sure", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 27.08 | 73.33 | 17,031 | 15,487 | 15.83 |
| 19 | 29.38 | 70.00 | 18,062 | 17,051 | 21.04 |
| 39 | 26.67 | 66.67 | 23,519 | 32,768 | 51.88 |
| 59 | 31.25 | 73.33 | 21,716 | 22,512 | 41.04 |
| 79 | 30.83 | 73.33 | 20,410 | 18,104 | 36.46 |
| 99 | 33.96 | 66.67 | 19,469 | 17,440 | 30.00 |
| 119 | 36.25 | 73.33 | 19,321 | 16,524 | 31.04 |
| 139 | 35.00 | 73.33 | 19,097 | 16,284 | 27.92 |
| 159 | 35.00 | 76.67 | 18,836 | 16,586 | 26.67 |
| 179 | 35.21 | 76.67 | 18,777 | 17,116 | 24.58 |
| 199 | 33.12 | 73.33 | 19,284 | 17,004 | 27.08 |

#### PowerOPD (alpha=5)

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-power-a5-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "power_opd", "opd_token_filter": "all", "opd_power_alpha": 5.0, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 29.38 | 76.67 | 16,259 | 14,906 | 13.75 |
| 19 | 29.79 | 73.33 | 18,320 | 17,057 | 21.67 |
| 39 | 21.25 | 56.67 | 25,539 | 32,768 | 60.21 |
| 59 | 32.92 | 70.00 | 21,626 | 21,880 | 39.17 |
| 79 | 33.75 | 70.00 | 20,386 | 18,920 | 35.62 |
| 99 | 31.67 | 73.33 | 19,866 | 18,114 | 31.67 |
| 119 | 35.62 | 66.67 | 19,716 | 18,387 | 29.58 |
| 139 | 34.38 | 66.67 | 19,224 | 17,686 | 27.29 |
| 159 | 37.50 | 76.67 | 17,617 | 15,214 | 22.50 |
| 179 | 35.21 | 70.00 | 18,147 | 15,620 | 24.38 |
| 199 | 34.79 | 66.67 | 18,452 | 16,274 | 22.29 |

#### Geometry-corrected OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-geometry-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "geometry_corrected", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 30.21 | 73.33 | 16,633 | 14,932 | 16.25 |
| 19 | 32.92 | 73.33 | 17,724 | 16,164 | 19.79 |
| 39 | 28.75 | 73.33 | 23,265 | 28,307 | 46.88 |
| 59 | 33.54 | 66.67 | 19,914 | 19,148 | 27.71 |
| 79 | 32.92 | 66.67 | 19,654 | 18,001 | 31.04 |
| 99 | 36.67 | 76.67 | 18,116 | 16,379 | 21.88 |
| 119 | 34.38 | 76.67 | 18,694 | 17,012 | 22.29 |
| 139 | 36.67 | 73.33 | 18,404 | 16,582 | 21.46 |
| 159 | 37.50 | 76.67 | 18,062 | 16,410 | 17.29 |
| 179 | 39.17 | 70.00 | 16,919 | 14,640 | 15.62 |
| 199 | 37.50 | 76.67 | 17,267 | 15,442 | 17.71 |

#### Bernoulli OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-bernoulli-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "bernoulli", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 28.75 | 73.33 | 16,962 | 16,030 | 14.37 |
| 19 | 30.21 | 70.00 | 18,594 | 17,350 | 21.04 |
| 39 | 30.21 | 63.33 | 21,922 | 21,792 | 40.42 |
| 59 | 33.96 | 73.33 | 20,301 | 19,204 | 30.63 |
| 79 | 33.33 | 73.33 | 18,632 | 17,706 | 20.21 |
| 99 | 35.62 | 73.33 | 17,893 | 15,232 | 18.33 |
| 119 | 35.21 | 70.00 | 17,722 | 15,988 | 18.33 |
| 139 | 37.50 | 70.00 | 17,610 | 16,396 | 12.71 |
| 159 | 38.54 | 76.67 | 17,307 | 16,014 | 13.33 |
| 179 | 37.71 | 73.33 | 16,932 | 14,865 | 13.33 |
| 199 | 38.54 | 76.67 | 16,709 | 15,575 | 10.21 |

#### Balanced Bernoulli OPD

- 输出目录：`outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-balanced-thinking-200-s1234-avg16`
- 配置：`{"opd_loss_type": "balanced_bernoulli", "opd_token_filter": "all", "opd_power_alpha": 0.5, "opd_sure_alpha": 1.0, "opd_balance_alpha": 0.5, "opd_balance_bins": 10, "opd_balance_max_weight": 5.0, "lr": 1e-06, "seed": 1234, "rollout_seed": 42, "num_rollout": 200, "eval_interval": 20, "save_interval": 20, "n_samples_per_eval_prompt": 16, "eval_max_response_len": 32768, "thinking": true}`

| step | Avg@16 | pass@16 | 平均长度 | 中位数长度 | 截断率 |
|---:|---:|---:|---:|---:|---:|
| 0 | 26.25 | 60.00 | 17,428 | 16,479 | 16.88 |
| 19 | 31.25 | 70.00 | 18,430 | 16,846 | 22.92 |
| 39 | 28.96 | 73.33 | 21,692 | 21,866 | 37.71 |
| 59 | 31.46 | 66.67 | 20,468 | 19,942 | 31.04 |
| 79 | 34.79 | 73.33 | 18,748 | 17,022 | 22.92 |
| 99 | 36.67 | 73.33 | 17,677 | 15,732 | 16.67 |
| 119 | 38.12 | 76.67 | 17,254 | 15,894 | 14.58 |
| 139 | 35.62 | 73.33 | 17,145 | 15,536 | 13.96 |
| 159 | 35.62 | 70.00 | 17,386 | 16,038 | 13.75 |
| 179 | 36.04 | 73.33 | 17,126 | 15,648 | 14.17 |
| 199 | 38.96 | 76.67 | 16,782 | 15,474 | 10.83 |


## 7.3 没有留下数字的部分

- DeepSeek 初始学生和 7B 老师自身的 thinking 评测（`results/deepseek-r1-distill-{base,7b}-thinking-*`）只有 `.pt` 文件。
- Qwen3-4B-Thinking-2507 老师只做了 tokenizer 检查，没有训练结果。
