# Bernoulli OPD 梯度尺度控制实验总结

> 用途：这份材料用于撰写论文中的 mechanism analysis / scale-control ablation。核心问题是：Bernoulli OPD 相对 Vanilla OPD 的提升，是否只是因为整体梯度或更新尺度更大，而不是因为它重新分配了不同置信度 token 的学习信号？

## 1. 实验动机

Vanilla OPD 在 student rollout token 上使用 teacher–student log-probability gap：

\[
A_t=\log p_T(y_t)-\log p_S(y_t),
\qquad
L_{\mathrm{Vanilla},t}=-\operatorname{sg}(A_t)\log p_S(y_t).
\]

它对 sampled-token logit 的梯度幅度为：

\[
|g_{\mathrm{Vanilla},t}|
=|\log p_T-\log p_S|(1-p_S).
\]

Bernoulli OPD 将 sampled token 看作一个 Bernoulli event：

\[
L_{\mathrm{Bern},t}
=-p_T\log p_S-(1-p_T)\log(1-p_S),
\]

其 sampled-token logit 梯度为：

\[
g_{\mathrm{Bern},t}=p_S-p_T.
\]

Bernoulli OPD 去除了 Vanilla 中对 high-confidence token 的显式 \((1-p_S)\) 抑制，因此会把更大比例的梯度质量重新分配给 high-confidence tokens。但这同时引出一个替代解释：

> Bernoulli OPD 的收益是否只是来自更大的整体参数梯度或更强的 optimizer update，而不是更合理的 token-level gradient allocation？

为排除这个简单的 global-scale explanation，我们设计了 gradient-norm-matched Bernoulli OPD，也称 **Match-Vanilla-Value Bernoulli OPD**。

## 2. Scale-control 方法

### 2.1 完全冻结的一步因果对照

三种方法从完全相同的初始 student checkpoint 出发，并共享：

- 完全相同的 student rollout token IDs；
- 完全相同的 teacher token scores；
- 完全相同的 response masks；
- 相同的 optimizer 配置与一次 optimizer update；
- 所有有效 response tokens 均参与训练。

首先分别计算 Vanilla 与未缩放 Bernoulli 的完整模型参数梯度 L2 norm：

\[
\|g_{\mathrm{Vanilla}}\|_2=8.1392762573,
\qquad
\|g_{\mathrm{Bern}}\|_2=9.9925883483.
\]

由此得到固定的全局系数：

\[
c=\frac{\|g_{\mathrm{Vanilla}}\|_2}
{\|g_{\mathrm{Bern}}\|_2}
=0.81453132798.
\]

Matched Bernoulli 的训练目标为：

\[
L_{\mathrm{MatchedBern}}=cL_{\mathrm{Bern}}.
\]

该系数只改变全局尺度，不改变：

- 每个 token 的更新方向；
- 不同 probability bins 之间的相对梯度分配；
- Bernoulli OPD 对 high-confidence token 的相对重视程度。

正式训练始终使用同一个固定系数，不进行逐 step 动态归一化。

### 2.2 训练配置

| 配置项 | 数值 |
|---|---:|
| Student | Qwen3-1.7B |
| Teacher | Qwen3-4B-Instruct-2507 |
| Thinking | disabled |
| Training data | DAPO Math |
| Seed | 1234 |
| GPU | 4 × GH200（2 actor + 2 rollout/teacher） |
| Learning rate | \(1\times10^{-6}\) |
| Global batch size | 64 |
| Training rollout maximum length | 12,000 |
| Matched Bernoulli training budget | 100 steps |
| Validation | AIME24 Avg@8，每 20 steps |
| Validation maximum length | 32,768 |
| Best checkpoint | step 39 |
| Checkpoint storage | model-only；最终只保留最佳 checkpoint |

正式五数据集评估使用相同的 decoding 配置：temperature 0.7、top-p 0.8、top-k 20、maximum response length 32,768。AIME24、AIME25、HMMT25、AMC23 使用 Avg@32；MATH500 使用 Avg@4。

## 3. 一步更新分析

### 3.1 整体尺度与实际 policy movement

| 指标 | Vanilla OPD | Bernoulli OPD | Matched Bernoulli OPD |
|---|---:|---:|---:|
| Global coefficient | 1.0000 | 1.0000 | **0.814531** |
| Full-parameter gradient L2 norm | 8.1393 | 9.9926 | **8.1384** |
| Training loss | 0.46416 | 0.39223 | 0.31948 |
| Mean \(|\Delta\log p_S|\) | 0.008907 | 0.009075 | **0.008920** |
| Mean \(|\Delta p_S|\) | 0.003248 | 0.003326 | **0.003292** |
| Mean teacher log-gap reduction | 0.000419 | 0.000277 | 0.000220 |
| Mean teacher probability-gap reduction | 0.000147 | 0.000175 | **0.000187** |
| Tokens moving toward teacher | 29.94% | 30.56% | **30.73%** |
| Update/teacher direction agreement | 52.35% | 52.72% | **52.78%** |

关键观察：

1. Matched Bernoulli 的完整参数梯度 norm 与 Vanilla 几乎完全一致：8.1384 vs. 8.1393。
2. Matched Bernoulli 与 Vanilla 的实际一步 mean \(|\Delta\log p_S|\) 也几乎一致：0.008920 vs. 0.008907。
3. 因此，该实验不仅在 raw gradient norm 上匹配，在初始化处产生的实际 policy movement 也非常接近。
4. 在相近整体 update magnitude 下，Matched Bernoulli 仍获得更高的 teacher probability-gap reduction 和更高的 toward-teacher fraction。

### 3.2 High-confidence token 的梯度重新分配

这里将 \(p_S\in[0.9,1.0]\) 定义为 high-confidence bin。

| 指标 | Vanilla OPD | Bernoulli OPD | Matched Bernoulli OPD |
|---|---:|---:|---:|
| High-confidence gradient-mass share | **1.44%** | **39.42%** | **39.42%** |
| High-confidence mean \(|\Delta\log p_S|\) | 0.000541 | 0.000573 | **0.000581** |
| High-confidence teacher log-gap reduction | 0.0000320 | 0.0000501 | **0.0000508** |
| High-confidence tokens moving toward teacher | 23.68% | 24.23% | **24.27%** |

正的全局缩放系数不会改变归一化后的 gradient-mass distribution。因此，Matched Bernoulli 在整体梯度 norm 与 Vanilla 相同的情况下，仍将约 39.4% 的 sampled-logit gradient-proxy mass 分配到 \(p_S\in[0.9,1.0]\) 的 token；Vanilla 对该区间仅分配约 1.44%。

这一结果支持以下机制解释：

> Bernoulli OPD 与 Vanilla OPD 的主要差别并不是一个统一的全局梯度放大，而是不同置信度 token 之间的梯度重新分配。特别是，Bernoulli OPD 显著恢复了 high-confidence token 的学习信号。

## 4. 五数据集正式结果

### 4.1 Accuracy

| 模型/方法 | Best step | AIME24@32 | AIME25@32 | HMMT25@32 | AMC23@32 | MATH500@4 | 五项平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 119 | 33.96% | 21.77% | 15.00% | 68.36% | 82.80% | **44.38%** |
| Bernoulli OPD | 39 | 39.58% | 33.02% | **19.90%** | 78.67% | 87.65% | **51.76%** |
| **Matched Bernoulli OPD** | **39** | **41.15%** | **34.06%** | 18.96% | **80.16%** | **88.60%** | **52.58%** |

### 4.2 Accuracy improvement

| 对比 | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项平均 |
|---|---:|---:|---:|---:|---:|---:|
| Bernoulli − Vanilla | +5.62 | +11.25 | +4.90 | +10.31 | +4.85 | **+7.38** |
| Matched Bernoulli − Vanilla | **+7.19** | **+12.29** | +3.96 | **+11.80** | **+5.80** | **+8.20** |
| Matched Bernoulli − Bernoulli | +1.57 | +1.04 | −0.94 | +1.49 | +0.95 | **+0.82** |

Matched Bernoulli 在五项平均上达到 52.58%，明显高于 Vanilla 的 44.38%，并略高于未缩放 Bernoulli 的 51.76%。除 HMMT25 外，Matched Bernoulli 在其他四个 benchmark 上均略高于标准 Bernoulli；鉴于当前只有一个 seed，这些小幅差异不应被解释为稳定优于标准 Bernoulli。

### 4.3 平均生成长度

| 模型/方法 | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项简单平均 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 12,730 | 10,892 | 11,290 | 5,915 | 2,711 | **8,708** |
| Bernoulli OPD | 20,161 | 18,575 | 19,559 | 10,744 | 4,645 | **14,737** |
| Matched Bernoulli OPD | 20,835 | 18,961 | 19,865 | 11,012 | 4,796 | **15,094** |

### 4.4 截断率

| 模型/方法 | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项简单平均 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 12.60% | 5.94% | 6.15% | 1.95% | 1.35% | **5.60%** |
| Bernoulli OPD | 26.04% | 15.10% | 15.21% | 6.25% | 1.75% | **12.87%** |
| Matched Bernoulli OPD | 28.02% | 15.21% | 17.92% | 6.25% | 2.10% | **13.90%** |

生成长度结果表明，scale-matched Bernoulli 仍然表现出与标准 Bernoulli 相似的长推理行为。因而，这一控制实验排除了“Bernoulli 的准确率收益完全来自更大的初始 raw gradient norm”，但没有解决 OPD/Bernoulli OPD 的生成长度膨胀问题。

## 5. 可以用于论文的结论

建议采用下面这种克制的表述：

> To rule out the possibility that Bernoulli OPD improves merely by inducing a larger optimization step, we construct a scale-controlled variant. On an exactly shared frozen rollout, we multiply the Bernoulli objective by a fixed coefficient of 0.8145, matching Vanilla OPD's full-parameter gradient norm (8.138 vs. 8.139) and yielding nearly identical one-step policy movement measured by mean absolute change in sampled-token log probability (0.008920 vs. 0.008907). Despite this matched initial update scale, the method preserves Bernoulli OPD's confidence-dependent gradient redistribution: the highest-confidence bin receives 39.4% of the gradient-proxy mass, compared with 1.4% under Vanilla OPD. The scale-controlled model obtains a five-benchmark average accuracy of 52.58%, compared with 44.38% for Vanilla OPD and 51.76% for standard Bernoulli OPD. These results suggest that Bernoulli OPD's advantage cannot be explained solely by a larger initial gradient norm; its redistribution of learning signal across confidence levels is a more plausible contributor.

中文版本：

> 为排除 Bernoulli OPD 的提升仅来自更大的整体优化步长，我们构造了一个梯度尺度控制版本。在完全相同的冻结 rollout 上，我们将 Bernoulli objective 乘以固定系数 0.8145，使其完整参数梯度 norm 与 Vanilla OPD 匹配（8.138 vs. 8.139），同时两者一步更新后的平均 \(|\Delta\log p_S|\) 也几乎相同（0.008920 vs. 0.008907）。即使整体初始更新尺度被匹配，该方法仍保留 Bernoulli OPD 的置信度相关梯度重分配：最高置信度区间获得 39.4% 的梯度代理质量，而 Vanilla OPD 仅为 1.4%。在五个数学 benchmark 上，尺度匹配版本的平均准确率为 52.58%，相比 Vanilla OPD 的 44.38% 仍有明显提升，并与标准 Bernoulli OPD 的 51.76% 相当。这说明 Bernoulli OPD 的收益不能仅由更大的初始梯度 norm 解释，更合理的解释是它改变了不同置信度 token 之间的学习信号分配。

## 6. 必须保留的实验边界

论文中不应把该实验写成“完全证明”，原因如下：

1. **单 seed。** 三组结果尚未提供多 seed 置信区间；Matched Bernoulli 相对标准 Bernoulli 的 +0.82 平均提升可能来自评估噪声。
2. **只在初始化处匹配。** 系数由初始冻结 rollout 标定并在训练中保持固定，并未保证每个训练 step 的 gradient norm 始终相同。
3. **Adam 的近似尺度不变性。** 对单一 loss 乘全局正系数时，Adam 的一阶与二阶矩会部分抵消该系数；默认 gradient clipping 也可能进一步削弱全局缩放的影响。这里的可信依据是额外实测了真实一步 \(|\Delta\log p_S|\)，而不仅仅是 raw gradient norm。
4. **Checkpoint selection 不完全一致。** 原始 Vanilla/Bernoulli 实验使用 AIME24 Avg@32 选择 checkpoint；Matched Bernoulli 的训练期验证使用 Avg@8。虽然最终五项正式评估协议相同，Avg@8 checkpoint selection 的噪声更大。
5. **能够支持的结论。** 当前结果支持“Bernoulli 的收益不只是更大的初始整体更新”，但不能证明 gradient redistribution 是唯一因果机制。

因此，论文中推荐使用：

> “cannot be explained solely by a larger initial update magnitude”

而避免：

> “proves that gradient redistribution is the sole reason for improvement.”

## 7. 数据来源与可复核文件

- 一步冻结-rollout 分析：`results/qwen3-1.7b-4b-one-step-causal-s1234/analysis/summary.json`
- Matched Bernoulli 训练日志：`logs/qwen3-1.7b-opd-bernoulli-alltoken-gradnorm-matched-100-s1234-avg8-3867718.log`
- Matched checkpoint：`outputs/qwen3-1.7b-opd-bernoulli-alltoken-gradnorm-matched-100-s1234-avg8/iter_0000039`
- AIME24/AIME25 正式评估：`logs/eval-bernoulli-gradnorm-matched-step39-aime-pair-aime_pair-k32-rseed42-3885942.log`
- HMMT25/AMC23 正式评估：`logs/eval-bernoulli-gradnorm-matched-step39-hmmt-amc-hmmt_amc_pair-k32-rseed42-3885944.log`
- MATH500 正式评估：`logs/eval-bernoulli-gradnorm-matched-step39-math500-math500-k4-rseed42-3885945.log`

