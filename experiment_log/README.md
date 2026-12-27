# 实验记录（按时间顺序）

这个目录是 OPD / Bernoulli OPD 项目全部实验的归档，目的是在服务器数据丢失后仍能回溯每个实验做了什么、结果是多少。
整理日期：2026-12-26。训练日志在 2026-11 之后已被清空，所以这里的数字来自当时留下的结果登记文件、
小型汇总文件和内部报告；每个文件都写明了数字的来源。

通用约定（除非另有说明）：AIME24、AIME25、HMMT25 各 30 题，AMC23 40 题，MATH500 500 题；
前四项报告 Avg@k（k 条采样的平均正确率），MATH500 报告 Avg@4。数字单位为 %。
Qwen 设置的评测解码为 T=0.7、top-p 0.8、top-k 20，non-thinking；训练采样为 T=1.0、top-p 1.0、不限 top-k。

## 目录

| 文件 | 时间 | 内容 |
|---|---|---|
| [01_setup_and_first_probe.md](01_setup_and_first_probe.md) | 2026-09-23 至 09-25 | 环境、OPSA 基线、第一次 logprob 探针 |
| [02_qwen_no_think_main.md](02_qwen_no_think_main.md) | 09-26 至 10-02 | 主设置 Qwen3-4B-Instruct → Qwen3-1.7B：Vanilla、GC、Bernoulli 及变体 |
| [03_seeds.md](03_seeds.md) | 10-02 起 | 多 seed 结果，以及论文 seed 表的问题 |
| [04_other_teachers.md](04_other_teachers.md) | 10-02 至 10-08 | 第二组模型的探索：DeepSeek/JustRL、Qwen3-0.6B、原版 Qwen3-8B、Qwen3-8B-DAPO-RL |
| [05_mechanism_analysis.md](05_mechanism_analysis.md) | 10-06 至 11-23 | 机制分析：固定 rollout、一步因果实验（toy）、高置信一步实验、训练动态、校准、案例 |
| [06_baselines_and_bernoulli_variants.md](06_baselines_and_bernoulli_variants.md) | 10-11 至 10-25 | SuRe、PowerOPD、Balanced Bernoulli、Hybrid、梯度尺度匹配 |
| [07_deepseek_thinking.md](07_deepseek_thinking.md) | 10-20 至 10-29 | thinking 设置：DeepSeek-R1-Distill-1.5B 学生，DeepSeek-7B 和 Skywork 老师 |
| [08_mbpp_plus.md](08_mbpp_plus.md) | 10-20 至 10-21 | 代码任务 MBPP+ 的迁移评测 |
| [09_paper_table_and_open_issues.md](09_paper_table_and_open_issues.md) | 11-01 至 11-09 | arXiv v1 的主表，以及记录与论文不一致的地方 |
| [10_td_opd.md](10_td_opd.md) | 12-03 前后 | 与 TD-OPD（Trajectory Dropout）和 Prefix OPD 结合 |
| [11_topk_and_highconf_bernoulli.md](11_topk_and_highconf_bernoulli.md) | 12-25 至 12-26 | Top-K forward/reverse KL、高置信 Bernoulli、T=1 重打分 |
| [12_extracted_from_dumps.md](12_extracted_from_dumps.md) | 12-26 | 从全部 rollout 文件提取的准确率、长度、截断率（含此前只存在于 `.pt` 的结果） |
| [13_huggingface_uploads.md](13_huggingface_uploads.md) | 12-27 | 上传到 Hugging Face 的 checkpoint 和结果，仓库名与校验值 |

## 原始文件

`raw/` 下是从工作区复制的小文件（共 287 个，不到 1 MB）：

- `raw/results/`：`results/` 下所有小于 400 KB 的 `.json`、`.csv`、`.md`、`.tsv`，保持原目录结构。
- `raw/outputs/`：各训练输出目录里的 `checkpoint_retention*.json`（最佳 step、最佳分数、保留的 step）。

没有复制的：模型权重、`.pt` rollout、`.parquet`、图片，以及每个超过 400 KB 的文件（主要是 MBPP+ 的逐样本结果）。

## 只存在于 `.pt` 里、还没有提取成数字的结果

下面这些评测只留下了 rollout 文件，没有任何文本形式的准确率。服务器数据丢失后它们将无法恢复，
需要在计算节点上用 `scripts/analyze_truncated_eval_dump.py` 提取：

- Hybrid（pS=0.5 分界）：`results/qwen3-1.7b-4b-hybrid-p0p5-step79-eval32768`、
  `results/qwen3-1.7b-qwen3-8b-dapo-hybrid-step59-eval38912`、`results/hybrid-p05-step19-resume`
- 原版 Qwen3-8B 老师下的 SuRe、PowerOPD、Balanced：`results/qwen3-1.7b-qwen3-8b-{sure-best-step59,power_matched-best-step59,balanced-best-step79}-eval32768`
- DeepSeek 初始学生和 7B 老师的 thinking 评测：`results/deepseek-r1-distill-{base,7b}-thinking-*`
- Bernoulli step 39 在 38,912 上限下的五项评测：`results/qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912`
- SuRe step 39 / 179 的 AIME24：`results/qwen3-1.7b-4b-sure-a1-step{39,179}-aime24-a32`
- Balanced Bernoulli、PowerOPD 各版本的逐项成绩（论文表里只有最终取用的数字）

## 相关文档

- `../reports/`：三份内部总结（尺度控制、老师依赖性、证据审计）和 Top-K 结果报告。
- `../examples/opsa/ACTIVE_EXPERIMENTS.md`：2026-10 的实验日志，含任务号和配置。
- `../examples/opsa/experiment_results.json`：主设置 11 个实验的登记文件。
- `../proposal/`：后续研究想法。

## 2026-12-26 补充

此前"只存在于 `.pt`"的评测结果已由任务 7383072 提取成文本，见 `12_extracted_from_dumps.md` 和 `extracted/`。
