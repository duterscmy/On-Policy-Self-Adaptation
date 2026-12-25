# 不同 Teacher 下 Bernoulli OPD 收益差异：现有证据整理

> 用途：供网页端 Agent 撰写论文中的 teacher-dependent analysis、discussion 和 limitation。本文只整理已经完成的实验与分析，不把尚未验证的解释写成定论。

## 1. 研究问题

当前实验出现了明显的 teacher-dependent behavior：

- Qwen3-1.7B 学习 **Qwen3-4B-Instruct-2507** 时，Bernoulli OPD 明显优于 Vanilla OPD；
- 学习原版 **Qwen3-8B** 时，Bernoulli 仅有较小增益；
- 学习数学强化后的 **Qwen3-8B-DAPO** 时，teacher 本身非常强，但 Bernoulli 相对 Vanilla 的增益仍然较小；
- **DeepSeek-R1-Distill-Qwen-1.5B → JustRL-DeepSeek-1.5B** 时，Bernoulli 与 Vanilla 基本处于同一水平，当前最佳 AIME24 结果甚至略低。

因此需要回答的不是“Bernoulli 是否在所有 teacher 上都更好”，而是：

> 在什么样的 teacher–student signal 下，恢复 high-confidence token 的梯度能够转化为更好的下游准确率？

现有证据说明，答案不能只归结为 teacher 更强、teacher–student 概率差更大，或 Bernoulli 的全局梯度更大。

## 2. 最重要的结果总览

### 2.1 Qwen3-1.7B 学习不同 Qwen teacher

下表中的增益均在同一个 teacher setting 内计算，因此不受不同 benchmark sampling protocol 的直接影响。4B 与原版 8B 使用五项正式评估；8B-RL 使用 AIME24/AIME25/HMMT25/AMC23 Avg@16 和 MATH500 Avg@4。

| Teacher setting | Teacher 五项平均 | Student base 五项平均 | Vanilla 五项平均 | Bernoulli 五项平均 | Bernoulli − Vanilla | Teacher − base headroom |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 64.12% | 29.02% | 44.38% | **51.76%** | **+7.38** | +35.10 |
| 原版 Qwen3-8B | 41.19% | 29.02% | 30.64% | **31.62%** | **+0.98** | +12.17 |
| Qwen3-8B-DAPO RL | 76.86% | 29.02% | 57.36% | **58.38%** | **+1.02** | +47.84 |

这一表格给出两个关键反例：

1. 原版 8B teacher 的能力和 headroom 较小，与蒸馏收益较弱一致；
2. 但 8B-RL teacher 的能力和 headroom 最大，Bernoulli 相对 Vanilla 的增益仍只有约 1 个点。

所以，**teacher quality/headroom 会影响 OPD 总体能学到多少，但不足以预测 Bernoulli 相对 Vanilla 的优势。**

### 2.2 逐 benchmark 结果

#### Qwen3-4B-Instruct-2507 teacher

评估协议：AIME24、AIME25、HMMT25、AMC23 Avg@32，MATH500 Avg@4，最大生成长度 32,768。

| 方法 | Best step | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 119 | 33.96% | 21.77% | 15.00% | 68.36% | 82.80% | 44.38% |
| Bernoulli OPD | 39 | **39.58%** | **33.02%** | **19.90%** | **78.67%** | **87.65%** | **51.76%** |
| Bernoulli − Vanilla | — | +5.62 | +11.25 | +4.90 | +10.31 | +4.85 | **+7.38** |

该 setting 中 Bernoulli 的收益跨越五个 benchmark，而不是只来自 AIME24 checkpoint selection。

#### 原版 Qwen3-8B teacher

评估协议：AIME24、AIME25、HMMT25、AMC23 Avg@32，MATH500 Avg@4，最大生成长度 32,768。

| 方法 | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项平均 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 15.63% | 10.83% | 6.46% | 46.95% | **73.35%** | 30.64% |
| Bernoulli OPD | **16.04%** | **12.40%** | **6.56%** | **50.23%** | 72.85% | **31.62%** |
| Bernoulli − Vanilla | +0.41 | +1.57 | +0.10 | +3.28 | −0.50 | **+0.98** |

原版 8B teacher 自身只有 41.19% 五项平均，显著弱于新版 4B teacher 的 64.12%。这可能解释整个 OPD setting 的弱提升，但仍不能单独解释 loss 之间的差异。

#### Qwen3-8B-DAPO RL teacher

评估协议：前四项 Avg@16，MATH500 Avg@4，最大生成长度 38,912。

| 方法 | AIME24 | AIME25 | HMMT25 | AMC23 | MATH500 | 五项平均 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla OPD | 50.21% | 39.79% | 25.42% | 82.19% | 89.20% | 57.36% |
| Bernoulli OPD | **51.04%** | **41.25%** | 25.42% | **82.97%** | **91.20%** | **58.38%** |
| Bernoulli − Vanilla | +0.83 | +1.46 | 0.00 | +0.78 | +2.00 | **+1.02** |

8B-RL teacher 本身达到 76.86% 五项平均，但更强的 teacher 并未带来更大的 Bernoulli-over-Vanilla gain。这是反对“teacher 越强，Bernoulli 越有效”这一简单解释的最直接证据。

### 2.3 DeepSeek → JustRL setting

当前可直接比较的是 AIME24 Avg@32 训练曲线中的最佳值；三种方法训练到的最远 step 不完全一致，因此只作为补充证据。

| 方法 | 最佳 AIME24 Avg@32 | Best step | 已记录最远 step |
|---|---:|---:|---:|
| Vanilla OPD | **51.04%** | 759 | 899 |
| Geometry-corrected OPD | 50.83% | 679 | 759 |
| Bernoulli OPD | 49.38% | 559 | 659 |

在这个 teacher–student pair 上，Bernoulli 并未表现出 4B setting 中的明显优势。它说明 4B 上的结果不是所有模型组合都会自动复现的普遍常数。

## 3. Fixed-rollout teacher-signal 对照

为排除 rollout 差异，我们已经在**完全相同的 Qwen3-1.7B base rollout**上，分别使用 Qwen3-4B-Instruct-2507 和 Qwen3-8B-DAPO RL teacher 打分。两位 teacher 看到相同的 585,751 个 sampled tokens，因此该比较只改变 teacher score。

### 3.1 全局 token-level signal

| Teacher | Token 数 | 平均 \(|p_T-p_S|\) | 平均 \(|\log p_T-\log p_S|\) | 平均 Vanilla proxy \(|A|(1-p_S)\) | 平均 Bernoulli proxy \(|p_T-p_S|\) |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 585,751 | **0.05973** | **0.21952** | **0.06863** | **0.05973** |
| Qwen3-8B-DAPO RL | 585,751 | 0.05347 | 0.18505 | 0.06094 | 0.05347 |

4B teacher 的平均 absolute probability gap 只比 8B-RL 高约 11.7%，absolute log-ratio 高约 18.6%，Vanilla proxy 高约 12.6%。这些差异方向上与 4B setting 的更大 Bernoulli gain 一致，但幅度远不足以单独解释 **+7.38 vs. +1.02** 的下游差距。

### 3.2 High-confidence bin 的梯度重分配

同一批 base rollout 中，约 90.24% 的 sampled tokens 位于 \(p_S\in[0.9,1.0]\)。

| Teacher | High-conf token 占比 | High-conf 平均 \(|p_T-p_S|\) | High-conf 平均 \(|A|\) | Vanilla mass 落在 high-conf | Bernoulli mass 落在 high-conf | Mass shift |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 90.24% | 0.03217 | 0.08103 | 2.95% | **48.60%** | +45.65 pp |
| Qwen3-8B-DAPO RL | 90.24% | 0.02761 | 0.06355 | 2.75% | **46.60%** | +43.85 pp |

这一结果很重要：

- 两个 teacher 下都存在 Vanilla 对 high-confidence token 的强烈几何抑制；
- Bernoulli 在两个 teacher 下都大幅恢复了 high-confidence gradient mass；
- 两者的重分配形态非常相似，但最终 benchmark gain 差异很大。

因此，**“存在 high-confidence suppression”是 Bernoulli 方法的动机，但仅凭这一统计事实还不能预测它最终是否会显著优于 Vanilla。** 还需要判断被恢复的 high-confidence signal 是否是有用、可学习且与正确推理相关的信号。

### 3.3 Teacher signal 对正确/错误 rollout 的判别能力

固定 rollout 共 120 条 sequence，其中 17 条正确、103 条错误。下面使用 sequence-level signal 区分正确与错误 rollout；AUROC 越高，说明信号越能区分结果质量。

| Teacher | Teacher log-prob AUROC | Log-ratio AUROC | Vanilla proxy AUROC | Bernoulli proxy AUROC | Bernoulli correct−incorrect margin |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 0.683 | 0.648 | 0.685 | **0.704** | **0.432** |
| Qwen3-8B-DAPO RL | 0.682 | 0.637 | 0.676 | **0.690** | 0.370 |

4B teacher 的 Bernoulli signal 对正确/错误 rollout 的判别略强，但差异不大，而且 bootstrap confidence intervals 重叠：

- 4B Bernoulli AUROC 95% CI：0.584–0.814；
- 8B-RL Bernoulli AUROC 95% CI：0.575–0.792。

所以当前结果最多支持：

> 4B teacher 提供的 Bernoulli signal 可能稍微更 outcome-aligned。

不能写成：

> 已证明 outcome discrimination 是 teacher-dependent gain 的唯一原因。

### 3.4 High-confidence signal 与结果质量

对 \(p_S\in[0.9,1.0]\) token，错误 rollout 与正确 rollout 的 Bernoulli absolute-signal 差值为：

| Teacher | Correct rollout | Incorrect rollout | Incorrect − correct |
|---|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 0.848 | 1.161 | **0.313** |
| Qwen3-8B-DAPO RL | 0.847 | 1.110 | 0.263 |

两位 teacher 都在错误 rollout 的 high-confidence tokens 上给出更强信号；4B 的 separation 稍大。这是一个有希望的解释方向：Bernoulli 恢复的不是任意 high-confidence token，而可能更集中地作用于与错误轨迹相关的 overconfident decisions。不过当前统计仍是相关性证据，不是因果证明。

## 4. 为什么“平均概率差”仍然不够

DeepSeek-R1-Distill-Qwen-1.5B → JustRL-DeepSeek-1.5B 的 base probe 给出：

| 指标 | 数值 |
|---|---:|
| Token 数 | 1,408,577 |
| Student probability mean / median | 0.6777 / 0.8793 |
| 平均 / 中位 \(|p_T-p_S|\) | **0.0621 / 0.0186** |
| 平均 / 中位 relative probability gap | 0.2443 / 0.0539 |
| Advantage mean / std | −0.1344 / 0.6037 |

它的平均 \(|p_T-p_S|=0.0621\) 与 Qwen 4B fixed-rollout 的 0.0597 相当，甚至略大；但 Bernoulli 并未优于 Vanilla。虽然两个 probe 的 student、rollout、长度和配置并不完全可比，这仍然清楚说明：

> Raw teacher–student discrepancy magnitude 本身不是充分条件。

更可能需要同时考虑：

1. discrepancy 出现在哪些置信度与位置区间；
2. signal 的正负方向；
3. signal 是否与正确性、答案形成和可教性相关；
4. 学生是否能够在有限训练 budget 内吸收这种 signal；
5. teacher 的推理风格与 student on-policy trajectory 是否兼容。

## 5. 现阶段可以支持的解释

### 5.1 已有较强证据支持

1. **Vanilla 的 high-confidence suppression 广泛存在。** 在 4B 和 8B-RL 两位 teacher 上，90% 以上 token 位于最高置信度 bin，但 Vanilla 分配给该 bin 的 gradient-proxy mass 只有约 3%。
2. **Bernoulli 确实改变了 gradient allocation。** 它将最高置信度 bin 的 mass 恢复到约 47%–49%。
3. **4B setting 的收益不只是全局梯度更大。** 已有 full-parameter gradient-norm matched 实验：固定系数 0.8145 后，Matched Bernoulli 的参数梯度 norm 和一步 \(|\Delta\log p_S|\) 与 Vanilla 几乎相同，但五项平均仍为 52.58%，明显高于 Vanilla 的 44.38%。
4. **Teacher quality 不是充分解释。** 最强的 8B-RL teacher 只产生约 +1.02 的 Bernoulli-over-Vanilla gain。
5. **Raw discrepancy magnitude 不是充分解释。** DeepSeek→JustRL 的平均 probability gap 并不小，但 Bernoulli 优势没有复现。

### 5.2 当前最合理但尚未完全验证的解释

Bernoulli 的收益取决于“被恢复的 high-confidence signal 是否有用”，而不是只取决于恢复了多少 signal。一个更完整的条件可能是：

\[
\text{Bernoulli benefit}
\approx
\text{high-confidence suppression severity}
\times
\text{signal correctness/teachability}
\times
\text{student–teacher trajectory compatibility}.
\]

其中：

- **suppression severity**：Vanilla 丢失了多少 high-confidence gradient mass；
- **signal correctness/teachability**：teacher 在这些 token 上的方向是否与更高成功率相关，而不是仅有大 disagreement；
- **trajectory compatibility**：teacher score 是否能在 student 自己生成的前缀上提供稳定、可吸收的监督。

现有结果对第二项提供了弱支持：4B teacher 的 Bernoulli correctness AUROC 和 high-confidence correct/incorrect separation 略高于 8B-RL。但差异尚不足以闭合整个因果链。

### 5.3 生成长度与截断可能是调节变量，而非主解释

8B-RL setting 中，训练后模型生成明显变长并出现较高截断率：

| 方法 | AIME24 平均长度 / 截断率 | AIME25 | HMMT25 | AMC23 | MATH500 |
|---|---:|---:|---:|---:|---:|
| Vanilla | 26,912 / 33.33% | 27,984 / 38.54% | 29,831 / 40.63% | 15,729 / 14.22% | 7,830 / 3.60% |
| Bernoulli | 26,305 / 28.33% | 27,544 / 35.83% | 29,582 / 35.63% | 15,085 / 11.72% | 7,573 / 2.80% |

Bernoulli 实际上略微降低了 8B-RL setting 的长度和截断率，却只带来约 1 点平均准确率增益。因此，截断会压缩性能、增加评估噪声，但不能单独解释为什么 4B 上 Bernoulli 的相对优势更大。

## 6. 现阶段不能声称的结论

论文中应避免以下表述：

1. “Teacher 越强，Bernoulli 越好。”8B-RL 是明确反例。
2. “Teacher–student 概率差越大，Bernoulli 越好。”DeepSeek→JustRL 不支持这一点。
3. “只要 Vanilla 的 high-confidence gradient mass 很低，Bernoulli 就一定提升。”4B 与 8B-RL 都有类似 imbalance，但收益不同。
4. “4B teacher 的信号已经被证明更正确。”目前 correctness AUROC 差异较小且置信区间重叠。
5. “Bernoulli 在所有模型组合上普遍优于 Vanilla。”当前证据支持的是显著的 setting-dependent improvement。

## 7. 建议网页端 Agent 采用的论文叙事

可以将分析写成三层逻辑：

### 第一层：确定方法机制

Vanilla OPD 的 sampled-logit gradient 含 \((1-p_S)\)，会系统性压低 high-confidence token 的梯度；Bernoulli OPD 重新分配这一信号。该现象在多个 teacher 上都成立。

### 第二层：排除简单替代解释

- Scale-matched Bernoulli 排除了“只是全局更新更大”；
- 8B-RL 反例排除了“teacher 越强就越有效”；
- DeepSeek→JustRL 反例排除了“平均 probability gap 越大就越有效”。

### 第三层：提出有边界的 teacher-dependent interpretation

Bernoulli 是否优于 Vanilla，不仅取决于 Vanilla 丢失了多少 high-confidence gradient，还取决于这些被恢复的信号是否与正确推理相关、是否可教，以及 teacher 是否能在 student on-policy trajectories 上提供兼容监督。4B teacher 在 outcome discrimination 与 high-confidence error separation 上略强，为这一解释提供初步但非决定性证据。

## 8. 可直接用于论文的中文段落

> Bernoulli OPD 的相对收益具有明显的 teacher dependence。在 Qwen3-1.7B 学习 Qwen3-4B-Instruct-2507 的设置中，Bernoulli OPD 在五个数学 benchmark 上相对 Vanilla OPD 平均提升 7.38 个百分点；然而，在原版 Qwen3-8B 和经过数学强化学习的 Qwen3-8B-DAPO teacher 上，该增益分别只有 0.98 和 1.02 个百分点。特别地，8B-DAPO teacher 本身远强于 4B teacher，因此 teacher quality 或 student–teacher performance headroom 无法单独解释这种差异。对完全相同 student rollout 的 teacher-scoring 分析进一步显示，两位 teacher 下都存在相似的 Vanilla high-confidence suppression：超过 90% 的 token 位于最高 student-confidence bin，而 Vanilla 仅向该 bin 分配约 3% 的 gradient-proxy mass；Bernoulli 则将其恢复到约 47%–49%。因此，几何失衡的存在本身也不是充分条件。4B teacher 的 Bernoulli signal 对 rollout correctness 的判别能力略高于 8B-DAPO teacher，但置信区间重叠。综合来看，Bernoulli OPD 的收益更可能取决于被恢复的 high-confidence signal 是否与正确、可学习的 teacher guidance 对齐，而不只是 teacher 强度、disagreement magnitude 或全局梯度尺度。

## 9. 可直接用于论文的英文段落

> The relative benefit of Bernoulli OPD is strongly teacher dependent. When distilling Qwen3-1.7B from Qwen3-4B-Instruct-2507, Bernoulli OPD improves the five-benchmark average by 7.38 percentage points over Vanilla OPD. In contrast, the corresponding gains are only 0.98 and 1.02 points with the original Qwen3-8B and the substantially stronger Qwen3-8B-DAPO teacher, respectively. The latter result rules out teacher quality or student–teacher performance headroom as a sufficient explanation. Scoring an identical set of student rollouts with the 4B and 8B-DAPO teachers further reveals nearly the same geometric imbalance under Vanilla OPD: more than 90% of sampled tokens fall into the highest student-confidence bin, yet this bin receives only about 3% of the Vanilla gradient-proxy mass; Bernoulli OPD restores it to approximately 47–49% for both teachers. Thus, the presence of high-confidence suppression alone also does not predict downstream gains. The 4B teacher yields slightly stronger correctness discrimination and separation between correct and incorrect trajectories under the Bernoulli signal, although the confidence intervals overlap. These observations suggest that Bernoulli OPD is most beneficial when the recovered high-confidence signal is not only large, but also correct, teachable, and compatible with student-generated trajectories.

## 10. 下一步最有判别力的分析

如果论文需要进一步闭环，优先级建议如下：

1. **Matched fixed-rollout causal update across teachers。** 在同一 base rollout 上分别用 4B 和 8B-RL teacher 做一次 Vanilla/Bernoulli 更新，匹配 full-model update norm，比较不同 probability bins 的 \(\Delta\log p_S\)、toward-teacher fraction 和 correctness-conditioned movement。
2. **Useful-disagreement analysis。** 不再只看 \(|p_T-p_S|\)，而是在每个 probability bin 内计算 teacher direction 与 outcome、answer extraction、future correctness 的关联。
3. **Teacher-swap controlled training。** 固定 student、rollout/data、训练 steps、评估协议和 checkpoint selection，只更换 teacher，至少重复 2–3 seeds。
4. **Trajectory compatibility。** 比较 teacher 对 student rollout、teacher rollout 和正确 student rollout 的 score margin，检验 teacher 在 off-policy/student-prefix 上是否仍提供可靠指导。
5. **Length-controlled evaluation。** 同时报告 accuracy、平均长度、截断率和 extracted-answer rate，避免长推理/截断掩盖 loss 差异。

其中第 1 项最接近因果验证；第 2 项最可能解释“同样恢复 high-confidence gradient，为何不同 teacher 的收益不同”。

## 11. 重要实验边界

1. 不同 teacher setting 的训练长度、最佳 checkpoint、评估 sample 数和最大长度并不完全统一；跨 setting 绝对数值应谨慎比较，主要依据应是每个 setting 内的 Bernoulli−Vanilla 差值。
2. 多数 setting 目前仍以单 seed 为主，约 1 个点的差距可能受 sampling 和 checkpoint-selection noise 影响。
3. Fixed-rollout correctness analysis 只有 17 条正确 sequence，统计功效有限。
4. DeepSeek 与 Qwen probe 的模型、rollout 与长度不同，只能用于否定“raw mean gap 是充分条件”，不能用于精确横向定量。
5. 当前证据能够支持 teacher dependence 和简单解释的排除，但尚未建立完整的、唯一的因果机制。

## 12. 数据来源

- Qwen 4B vs. 8B-RL fixed-base-rollout teacher signal：`results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal/analysis/`
- 关键 probability-bin 数值：`results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal/analysis/probability_bin_statistics.csv`
- Correctness discrimination：`results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal/analysis/outcome_discrimination.csv`
- High-confidence outcome statistics：`results/qwen3-1.7b-fixed-base-rollout-4b-vs-8b-rl-teacher-signal/analysis/high_confidence_outcome_statistics.csv`
- 原版 Qwen3-4B vs. Qwen3-8B fixed-rollout analysis：`results/qwen3-1.7b-fixed-rollout-4b-vs-8b/analysis/summary.json`
- DeepSeek→JustRL base probe：`results/deepseek-r1-distill-justrl-base-probe-s1234/analysis/summary.json`
- DeepSeek→JustRL AIME24 curves：`results/deepseek-justrl-opd-evaluations.json`
- Bernoulli scale-control 总结：`slime-upstream/reports/BERNOULLI_SCALE_CONTROL_SUMMARY.md`

