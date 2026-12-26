# 10 与其他方法结合：TD-OPD 和 Prefix OPD（2026-12-03 前后）

TD-OPD 指 Trajectory Dropout（arXiv:2609.33455）：训练前向时把回答里一部分 token 对学生隐藏。
Prefix OPD 1024 的准确定义在本地没有找到记录（代码和脚本里都没有），从名字推测是把训练 rollout 限制在前 1,024 个 token 的变体，待作者确认。
这里测试两种方法单独使用，以及各自与 Bernoulli 叠加。

## 设置

主设置（Qwen3-4B-Instruct → Qwen3-1.7B，non-thinking，seed 1234）。遮挡比例 ρ = 0.2，最多 8 个遮挡区间，window 0。
按训练中的 AIME24 Avg@8 选 checkpoint。

## 结果

前四项 Avg@32，MATH500 Avg@4。

| 方法 | 选中 step | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 平均 | 相对 Vanilla |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 119 | 33.96 | 21.77 | 15.00 | 68.36 | 82.80 | 44.38 | — |
| Prefix OPD 1024 | 未记录 | 36.04 | 22.50 | 16.88 | 67.03 | 83.00 | 45.09 | +0.71 |
| Prefix OPD 1024 + Bernoulli | 未记录 | 37.29 | 25.42 | 18.33 | 75.47 | 84.80 | 48.26 | +3.88 |
| TD + Vanilla | 159 | 31.35 | 21.88 | 14.48 | 69.14 | 82.20 | 43.81 | −0.57 |
| TD + Bernoulli | 79 | 34.17 | 25.10 | 13.75 | 68.67 | 84.20 | 45.18 | +0.80 |
| Bernoulli | 39 | 39.58 | 33.02 | 19.90 | 78.67 | 87.65 | 51.76 | +7.38 |

训练中 AIME24 Avg@8 的最佳值：TD + Vanilla 36.67（step 159，训练到 199），TD + Bernoulli 35.42（step 79，训练到 119）。
来源：`raw/outputs/qwen3-1.7b-opd-td-r0p2-{vanilla,bernoulli}-all-s1234-avg8/checkpoint_retention.json`。

## 数字的可靠性

Prefix OPD 的两行和 TD 的两行都出自作者在 2026-12-26 提供的汇总表"与其他方法结合"；TD 的两行与 2026-12-03 的会话记录一致。
Prefix OPD 是在另一个集群上跑的（作者 2026-12-26 说明），所以配置细节（步数、seed、选点方式、任务号）在本集群没有记录；表中数值都落在 Avg@32 / Avg@4 的可取格点上。

五项评测的表里 TD 的部分最早来自 2026-12-03 的会话记录。评测日志已删除，对应的 checkpoint 也已删除，这张表**无法从原始文件复核**。
本地文件里只能核对到上面两个 Avg@8 的最佳值。表里的选中 step 在会话记录里写作 160 和 80（从 1 开始计数），这里统一成从 0 开始。

## 结论和限制

- TD 单独用与 Vanilla 持平；叠加到 Bernoulli 上比单独的 Bernoulli 低 6.58，五项全部更低。
- Prefix OPD 单独用也与 Vanilla 持平（+0.71）；叠加 Bernoulli 后比 Prefix OPD 高 3.17，但比单独的 Bernoulli 低 3.50。
- 两种结合都满足同一规律：换成 Bernoulli loss 有提升，但都不如直接用 Bernoulli。
- 单 seed；两组都没跑满 200 步（TD + Vanilla 约 190 步时手动停止，TD + Bernoulli 在 120 步停止）。
- 与 TD-OPD 原论文不可直接比较：原文用老师做对的约 9.8k 子集、batch 128、weight decay 0.01、16k 回答长度，评测集也不同。
  原文报告相对 OPD +4.5，这里没有复现出这个提升。
- 已知问题：`test_trajectory_dropout.py::test_flex_without_spans_matches_transformer_engine_thd` 上次在计算节点上是失败的。
