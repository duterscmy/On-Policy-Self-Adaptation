# 01 环境搭建与第一次探针（2026-09-23 至 09-25）

## 做了什么

- 在 Arrhenius（GH200 / aarch64）上搭好 Slime + SGLang + Megatron 的运行环境，移植了 OPSA 基线。
- 跑通 Vanilla OPD 和固定模式 OPSA 的端到端 smoke。
- 实现参数化的 OPD 目标：`--opd-loss-type vanilla|geometry_corrected|bernoulli|weighted`，
  `--opd-token-filter all|high_conf|bottom_percent`。
- 第一次 logprob 探针：Qwen3-1.7B 对 Qwen3-4B（`opd_logprob_probe/`，09-23）。

## 留下的结果

固定模式 OPSA smoke（来源：`PROJECT_HANDOFF.md`）：

| 指标 | 值 |
|---|---:|
| 被选中的 token 比例 | 0.19921875（204 / 1024） |
| advantage 均值 | −0.5 |
| 负 advantage 比例 | 1.0 |

GC + 高置信 smoke（任务 2956607）：选中 917 / 1024 = 0.8955 的 token。单元测试任务 2956338：10 项通过。

## 主设置的默认配置（09-25 定下，此后沿用）

| 项 | 值 |
|---|---|
| 学生 / 老师 | Qwen3-1.7B / Qwen3-4B-Instruct-2507，non-thinking |
| 训练数据 | DAPO-Math-17k |
| 每步 | 64 条 rollout，每题 1 条 |
| 训练回答上限 | 12,000 token |
| 学习率 | 1e-6 常数，weight decay 0.1，gradient clipping 1.0 |
| 训练中评测 | 每 20 步 AIME24，上限 32,768 token |
| GPU | 4 张 GH200（2 张训练，2 张 rollout 和老师） |

## 说明

- 更早的短对比实验及其 checkpoint、日志已在 09-25 按要求删除；它们的老师和评测设置与后来不同，不能当作基线。
- 09-23 探针的分箱统计在 `opd_logprob_probe/runs/aime_qwen3_1p7b_vs_4b/analysis/`，这次整理没有读取。
