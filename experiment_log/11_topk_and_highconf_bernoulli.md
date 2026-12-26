# 11 Top-K KL、高置信 Bernoulli、T=1 重打分（2026-12-25 至 12-26）

完整的数字、曲线和文件路径在 `../reports/TOPK_KL_AND_HIGHCONF_BERNOULLI_RESULTS.md`，这里只记结论和实验过程。
主设置，seed 1234，rollout_seed 42。

## 11.1 Top-K forward / reverse KL

动机：论文只用采样 token 的概率，审稿人会问"为什么不用老师的完整分布"。
定义：老师 top-32 token 加一个合并的"其他"类，共 33 类；老师和学生都用 T=1 的原始分布。
K=32 覆盖老师约 99.9% 的概率质量，所以实际上等价于全词表 KL。

| 方法 | 选中 step | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 平均 | 不含 AIME24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla（已有） | 119 | 33.96 | 21.77 | 15.00 | 68.36 | 82.80 | 44.38 | 46.98 |
| Top-K reverse KL | 99 | 34.48 | 21.56 | 14.06 | 70.78 | 82.50 | 44.68 | 47.23 |
| Top-K forward KL | 79 | 39.90 | 27.81 | 14.58 | 74.84 | 84.25 | 48.28 | 50.37 |
| Top-K forward KL，重跑到 step 39 | 39 | 38.75 | 33.54 | 19.69 | 78.44 | 87.40 | 51.56 | 54.77 |
| Bernoulli（已有） | 39 | 39.58 | 33.02 | 19.90 | 78.67 | 87.65 | 51.76 | 54.81 |

- reverse KL 与 Vanilla 持平：Vanilla 的问题不在单样本估计的方差。
- forward KL 介于 Vanilla 和 Bernoulli 之间；在 AIME24 上与 Bernoulli 持平，其余四项都低。
- 单 seed。两个训练在曲线持平后手动停止（forward 在 step 188，reverse 在 step 159）。
- 任务：训练 7327669 / 7327671，评测 7372479 / 7372481。单元测试 7320146（52 项通过）。

**forward KL 重跑到 step 39（2026-12-26，训练 7380665，评测 7380666）。** 相同 seed 重新训练 40 步，只在 step 39 评测。
五项平均 51.56，比同一方法 step 79 的 48.28 高 3.28，与 Bernoulli step 39 的 51.76 相差 0.20；除 AIME24 外四项都高于 step 79。
AIME24 为 38.75（上次同一步 39.69，step 79 为 39.90），所以按 AIME24 选点会错过这个 checkpoint。
step 39 的回答长度中位数 / 截断率：AIME24 20,956 / 26.1%，AIME25 20,369 / 20.4%，HMMT25 20,336 / 19.0%，AMC23 7,347 / 6.7%，MATH500 1,336 / 2.8%。
第 0 步 loss 0.583、梯度范数 20.5，与原训练一致。checkpoint：`outputs/qwen3-1.7b-opd-topk-forward-kl-k32-all-40-s1234/iter_0000039`；
40 步训练 rollout 和全部评测回答在 `results/qwen3-1.7b-opd-topk-forward-kl-k32-all-40-s1234-rollouts/`。

## 11.2 只训练高置信 token 的 Bernoulli

与已有的 Vanilla 高置信实验配对：阈值 pS > 0.9，loss 按全部有效 token 归一化，100 步，AIME24 Avg@8。任务 7319782。

| step | Vanilla 高置信 | Bernoulli 高置信 |
|---:|---:|---:|
| 0 | 12.92 | 12.92 |
| 19 | 16.67 | 13.75 |
| 39 | 20.42 | 30.42 |
| 59 | 23.33 | 34.58 |
| 79 | 24.17 | 33.33 |
| 99 | 25.42 | 29.17 |

同样只看高置信 token，Bernoulli 的最佳值比 Vanilla 高约 9 分。单 seed，每点 240 条回答。
Vanilla 高置信的原始训练任务是 3957467（10-17），输出目录已不存在。

## 11.3 用 T=1 的学生概率重算老师对比

附录里老师对比分析的 pS 原来用的是采样器返回的概率。用学生在 T=1 下对同一批 token 重新打分后的数字见 05 号文件 5.4。
任务 7310702。结果写在 `results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal/analysis_student_t1/`。

## 11.4 观察到的现象：回答长度先涨后跌

三个实验的 AIME24 回答长度都先大幅上涨再回落，而准确率在回落时基本不变。记录和后续研究设想在 `../proposal/opd-length-dynamics/README.md`。

## 11.5 这一阶段定下的做法

- 以后的训练默认保留所有 checkpoint，只存模型权重。
- 训练前不再评测 step 0。
