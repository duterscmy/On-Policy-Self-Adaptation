# 12 从 rollout 文件提取的数字（2026-12-26）

任务 7383072 读取了 `results/` 下全部 223 个 `.pt` 文件，逐个写成 `extracted/` 下的 JSON（含每道题的采样数和答对数），汇总见 `extracted/INDEX.md`。
脚本是 `scripts/extract_eval_dump_summaries.py`，只读，不修改也不删除任何 `.pt`。

- 准确率用的是文件里保存的当时评分，没有重新判分。
- 163 个是样本列表，已提取；49 个是打分或统计张量，不含回答，只记录了结构；11 个保存的是 `Sample` 对象而不是字典，脚本当时没有处理，记录为 error（它们都是"固定 rollout 由某模型打分"的文件，不是评测结果）。
- 训练 rollout（题目来自 DAPO）没有任务评分，准确率为空。
- 核对：Top-K forward 最佳点的 AIME25 / HMMT25 / AMC23 / MATH500 提取值为 27.81 / 14.58 / 74.84 / 84.25，与评测日志一致。

## 每个评测目录的五项成绩

一个目录里同一基准只有一个文件时列在这里；"k"是每题采样数。五项齐全才给平均。

| 目录 | k（AIME24 / MATH500） | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 平均 |
|---|---|---:|---:|---:|---:|---:|---:|
| `deepseek-r1-distill-7b-thinking-aime24-avg16` | 16 / — | 57.08 |  |  |  |  |  |
| `deepseek-r1-distill-7b-thinking-math500-avg4` | — / 4 |  |  |  |  | 91.85 |  |
| `deepseek-r1-distill-7b-thinking-remaining-avg16` | — / — |  | 40.00 | 23.33 | 90.47 |  |  |
| `deepseek-r1-distill-base-thinking-aime24-avg16` | 16 / — | 30.21 |  |  |  |  |  |
| `deepseek-r1-distill-base-thinking-math500-avg4` | — / 4 |  |  |  |  | 81.45 |  |
| `deepseek-r1-distill-base-thinking-remaining-avg16` | — / — |  | 24.58 | 13.96 | 69.22 |  |  |
| `deepseek-r1-distill-justrl-base-probe-s1234` | 4 / — | 29.17 |  |  |  |  |  |
| `deepseek-r1-distill-qwen1p5b-to-deepseek-qwen7b-poweropd-a5-paper1500-step1499-eval32168` | 32 / 4 | 30.63 | 23.96 | 13.75 | 70.16 | 82.60 | 44.22 |
| `deepseek-r1-distill-qwen1p5b-to-skywork7b-poweropd-a5-paper1500-step1499-eval32168` | 32 / 4 | 30.94 | 24.69 | 15.52 | 67.42 | 82.65 | 44.24 |
| `hybrid-p05-step19-resume` | 32 / — | 23.23 |  |  |  |  |  |
| `qwen3-1.7b-4b-balanced-bernoulli-a0.5-b10-w5-step39-expanded-32768` | — / 4 |  | 33.23 | 19.17 | 78.36 | 87.35 |  |
| `qwen3-1.7b-4b-bernoulli-alltoken-gradnorm-matched-step39-eval32768` | 32 / 4 | 41.15 | 34.06 | 18.96 | 80.16 | 88.60 | 52.58 |
| `qwen3-1.7b-4b-hybrid-p0p5-step79-eval32768` | 32 / 4 | 32.50 | 24.79 | 15.10 | 67.81 | 81.80 | 44.40 |
| `qwen3-1.7b-4b-poweropd-a5-paper1500-step1499-eval32768` | 32 / 4 | 38.65 | 26.46 | 18.23 | 71.09 | 83.90 | 47.67 |
| `qwen3-1.7b-4b-poweropd-a5-step59-eval32768` | 32 / 4 | 32.81 | 22.81 | 16.67 | 68.59 | 82.60 | 44.70 |
| `qwen3-1.7b-4b-poweropd-a5-update-matched-step119-eval32768` | 32 / 4 | 34.48 | 25.31 | 15.83 | 68.44 | 83.05 | 45.42 |
| `qwen3-1.7b-4b-sure-a1-step139-expanded-32768` | — / 4 |  | 23.02 | 14.48 | 69.84 | 82.30 |  |
| `qwen3-1.7b-4b-sure-a1-step179-aime24-a32` | 32 / — | 33.33 |  |  |  |  |  |
| `qwen3-1.7b-4b-sure-a1-step39-aime24-a32` | 32 / — | 32.19 |  |  |  |  |  |
| `qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912` | 32 / 4 | 40.42 | 34.38 | 19.58 | 79.61 | 87.80 | 52.36 |
| `qwen3-1.7b-opd-topk-forward-kl-k32-all-200-s1234-best-expanded-rollouts` | — / 4 |  | 27.81 | 14.58 | 74.84 | 84.25 |  |
| `qwen3-1.7b-opd-topk-reverse-kl-k32-all-200-s1234-best-expanded-rollouts` | — / 4 |  | 21.56 | 14.06 | 70.78 | 82.50 |  |
| `qwen3-1.7b-qwen3-8b-balanced-best-step79-eval32768` | 32 / 4 | 14.58 | 11.25 | 6.77 | 46.80 | 72.80 | 30.44 |
| `qwen3-1.7b-qwen3-8b-dapo-balanced-step59-eval38912` | 16 / 1 | 52.29 | 40.62 | 26.25 | 84.06 | 90.00 | 58.65 |
| `qwen3-1.7b-qwen3-8b-dapo-hybrid-step59-eval38912` | 16 / 1 | 53.54 | 38.12 | 22.92 | 84.06 | 89.00 | 57.53 |
| `qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-paper1500-step1499-eval38912` | 16 / 4 | 52.50 | 39.17 | 24.38 | 85.31 | 89.45 | 58.16 |
| `qwen3-1.7b-qwen3-8b-dapo-poweropd-a5-step79-eval38912` | 16 / 1 | 50.83 | 41.25 | 25.83 | 81.88 | 89.20 | 57.80 |
| `qwen3-1.7b-qwen3-8b-dapo-step39-truncation-analysis` | 8 / — | 46.25 |  |  |  |  |  |
| `qwen3-1.7b-qwen3-8b-power_matched-best-step59-eval32768` | 32 / 4 | 13.96 | 10.52 | 6.67 | 46.88 | 72.05 | 30.01 |
| `qwen3-1.7b-qwen3-8b-sure-best-step59-eval32768` | 32 / 4 | 14.69 | 10.00 | 5.31 | 45.16 | 72.05 | 29.44 |
| `qwen3-8b-dapo-sure-step99-maxlen38912` | 16 / 1 | 48.75 | 39.58 | 25.42 | 82.66 | 88.80 | 57.04 |

表中省略了两个目录，因为它们的数字不是基准成绩：
- `qwen3-1.7b-opd-topk-forward-kl-k32-all-40-s1234-rollouts` 是训练 rollout，少数 DAPO 题目的文本与评测题重合而被归到基准名下，且没有任务评分。
- `qwen3-1.7b-4b-ood-case-search` 是为找案例而挑选的题目子集。

Top-K 两个最佳点的 AIME24 成绩来自训练中的评测，没有单独的 rollout 文件，所以表里为空（forward 39.90，reverse 34.48）。

长度中位数为 1、截断 100% 的几行（见下表）是只生成 1 个 token 的运行时探针，不是评测。

## 一个目录里同一基准有多个文件的情况

这些目录包含多个 checkpoint 或多种方法的评测，逐文件列出。

| 文件 | 基准 | k | 准确率 % | 长度中位数 | 截断 % |
|---|---|---:|---:|---:|---:|
| `deepseek-r1-distill-opd-fixed-probe-s1234/generated_base/rollout_data/eval_0.pt` | aime24 | 4 | 27.50 | 12260 | 21.67 |
| `deepseek-r1-distill-opd-fixed-probe-s1234/generated_step99/rollout_data/eval_0.pt` | aime24 | 1 | 0.00 | 1 | 100.00 |
| `opd-fixed-probe-s5678/generated_base/rollout_data/eval_0.pt` | aime24 | 4 | 12.50 | 2528 | 5.83 |
| `opd-fixed-probe-s5678/generated_step199/rollout_data/eval_0.pt` | aime24 | 4 | 33.33 | 9478 | 0.83 |
| `opd-fixed-probe-s5678/generated_step39/rollout_data/eval_0.pt` | aime24 | 4 | 36.67 | 23982 | 32.50 |
| `qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/generated_base/rollout_data/eval_0.pt` | aime24 | 1 | 13.33 | 2390 | 0.00 |
| `qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/generated_step119/rollout_data/eval_0.pt` | aime24 | 1 | 26.67 | 10454 | 40.00 |
| `qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/generated_step19/rollout_data/eval_0.pt` | aime24 | 1 | 20.00 | 4731 | 0.00 |
| `qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/generated_step39/rollout_data/eval_0.pt` | aime24 | 1 | 26.67 | 12000 | 73.33 |
| `qwen3-1.7b-4b-bernoulli-checkpoint-dynamics-s1234/generated_step79/rollout_data/eval_0.pt` | aime24 | 1 | 26.67 | 11002 | 43.33 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/base/rollout_data/eval_0.pt` | aime24 | 4 | 14.17 | 2465 | 5.83 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/bernoulli/rollout_data/eval_0.pt` | aime24 | 4 | 40.00 | 22530 | 28.33 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/geometry/rollout_data/eval_0.pt` | aime24 | 4 | 33.33 | 22292 | 37.50 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/power_update_matched/rollout_data/eval_0.pt` | aime24 | 4 | 35.00 | 11138 | 6.67 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/sure/rollout_data/eval_0.pt` | aime24 | 4 | 33.33 | 9665 | 15.83 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/teacher/rollout_data/eval_0.pt` | aime24 | 4 | 64.17 | 6067 | 10.83 |
| `qwen3-1.7b-4b-best-confidence-distribution-aime24-k4-l32768/vanilla/rollout_data/eval_0.pt` | aime24 | 4 | 36.67 | 10762 | 13.33 |
| `qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed/runtime_bernoulli/generated_step39/rollout_data/eval_0.pt` | aime24 | 1 | 0.00 | 1 | 100.00 |
| `qwen3-1.7b-4b-best-vanilla-vs-bernoulli-fixed/runtime_vanilla/generated_step119/rollout_data/eval_0.pt` | aime24 | 1 | 0.00 | 1 | 100.00 |
