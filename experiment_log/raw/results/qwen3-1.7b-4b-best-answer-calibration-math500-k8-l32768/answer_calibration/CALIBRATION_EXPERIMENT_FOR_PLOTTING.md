# MATH-500 Answer-Level Consistency Calibration

## 1. 实验目的

比较不同 on-policy distillation 方法的最优 checkpoint 与 Base 模型之间的答案级 calibration 差异，主要报告 Expected Calibration Error（ECE），同时报告 Accuracy、Brier score、NLL、RMSCE、MCE、置信度偏差和 reliability diagram 数据。

这里的“4B setting”表示训练时使用 **Qwen3-4B-Instruct-2507 teacher**；所有被评估的模型都是 **Qwen3-1.7B student**，不是 4B student。

## 2. 被评估模型

| Key | Model | Checkpoint |
|---|---|---:|
| `base` | Base | Qwen3-1.7B pretrained |
| `vanilla` | Vanilla OPD | step 119 |
| `geometry` | Geometry-corrected OPD | step 39 |
| `bernoulli` | Bernoulli OPD | step 39 |
| `balanced` | Balanced Bernoulli OPD | step 39 |
| `sure` | SuRe | step 139 |
| `power` | PowerOPD alpha=5 update-matched | step 119 |

Balanced Bernoulli 使用 `alpha=0.5`、10 个 student-probability bins、`max_weight=5`。

每种方法使用此前根据原实验选择的最优 checkpoint；没有根据本次 MATH-500 calibration 结果重新选择 checkpoint。

## 3. 数据与生成设置

- 数据集：MATH-500
- 题目数：500
- 每题每模型采样数：8
- 每模型回答数：4,000
- 模型数：7
- 总回答数：28,000
- 推理引擎：SGLang
- Attention backend：Triton
- Thinking：关闭
- Temperature：0.7
- Top-p：0.8
- Top-k：20
- 最大生成长度：32,768 tokens
- 基础随机种子：42
- 单条回答种子：`42 + problem_index * 8 + sample_id`
- 所有模型使用相同的问题、chat template、采样参数和采样种子。

## 4. Confidence 与正确性定义

对于每一道题：

1. 从8个采样回答中抽取最终答案。
2. 对答案进行数学规范化。
3. 使用 exact match、MathD grader 和 SymPy grader 将数学等价答案聚类。
4. 无法抽取答案的回答归入 `<INVALID>` 类。
5. 最大答案簇作为模型对该题的预测。
6. 如果多个答案簇并列，选择包含最早生成回答的答案簇。
7. Confidence 定义为：

   ```text
   confidence = modal_cluster_size / 8
   ```

8. 最大答案簇对应答案是否通过数学判分，作为该题的 correctness 标签。

因此 confidence 只能取：

```text
0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0
```

这里的 confidence 是 **sampling-based answer consistency confidence**，不是语言模型对所有可能正确解答分配的精确总概率。

## 5. 统计方法

### Expected Calibration Error

使用10个 `[0,1]` 上的等宽 confidence bins：

```text
ECE = sum_b (n_b / N) * abs(mean_confidence_b - accuracy_b)
```

### Brier score

```text
Brier = mean((confidence - correctness)^2)
```

越低越好。Brier 同时考虑预测是否正确以及 confidence 与二元结果之间的距离。

### Signed calibration gap

```text
signed_gap = mean_confidence - accuracy
```

- 正值：整体偏 overconfident。
- 负值：整体偏 underconfident。

### 置信区间

- Bootstrap 次数：10,000
- Bootstrap seed：20261021
- 重采样单位：题目
- 单模型区间：problem-level bootstrap percentile 95% CI
- 相对 Base 的差值：使用相同题目索引进行 paired problem-level bootstrap

## 6. 主要结果

所有数值在下表中以百分比或 percentage points 展示。

| Model | Majority Accuracy | Mean Confidence | Signed Gap | ECE (95% CI) | ΔECE vs Base, paired 95% CI | Brier | Tie Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 76.60% | 78.12% | +1.53 pp | **2.67%** [2.62, 6.60] | 0.00 [0.00, 0.00] pp | 0.1067 | 8.60% |
| Vanilla OPD | 88.40% | 88.00% | -0.40 pp | 4.80% [3.45, 7.20] | +2.13 [-1.80, 3.30] pp | 0.0659 | 3.20% |
| Geometry-corrected OPD | 89.60% | 89.55% | -0.05 pp | 5.15% [3.80, 7.25] | +2.48 [-1.45, 3.38] pp | 0.0518 | 4.20% |
| Bernoulli OPD | **91.80%** | 91.25% | -0.55 pp | 3.80% [2.50, 5.85] | +1.13 [-2.80, 2.00] pp | 0.0491 | 2.40% |
| Balanced Bernoulli OPD | 90.80% | 91.20% | +0.40 pp | **3.40%** [2.48, 5.55] | +0.72 [-2.95, 1.80] pp | **0.0472** | 2.80% |
| SuRe | 87.60% | 88.15% | +0.55 pp | 6.20% [4.42, 8.45] | +3.53 [-0.68, 4.43] pp | 0.0643 | 3.60% |
| PowerOPD alpha=5 | 88.40% | 87.83% | -0.58 pp | 4.17% [2.80, 6.55] | +1.50 [-2.45, 2.68] pp | 0.0632 | 2.80% |

### Brier 相对 Base 的 paired bootstrap 结果

| Model | ΔBrier vs Base | Paired 95% CI |
|---|---:|---:|
| Vanilla OPD | -0.0407 | [-0.0573, -0.0240] |
| Geometry-corrected OPD | -0.0548 | [-0.0711, -0.0389] |
| Bernoulli OPD | -0.0576 | [-0.0741, -0.0414] |
| Balanced Bernoulli OPD | **-0.0595** | **[-0.0766, -0.0429]** |
| SuRe | -0.0424 | [-0.0593, -0.0258] |
| PowerOPD alpha=5 | -0.0435 | [-0.0588, -0.0287] |

## 7. 结果解读

1. Base 的 ECE 点估计最低，为 2.67%。
2. 所有训练方法相对 Base 的 paired ΔECE 置信区间都跨过0，因此不能声称任何方法显著改善或恶化 ECE。
3. Balanced Bernoulli 的 ECE 为 3.40%，是所有训练方法中最低的；它与 Base 的差值仅为 +0.72 pp，paired 95% CI 为 `[-2.95, 1.80]` pp。
4. Bernoulli 的 majority-answer accuracy 最高，为 91.80%；Balanced Bernoulli 为 90.80%。
5. Balanced Bernoulli 的 Brier score 最低，为 0.0472。所有训练方法相对 Base 的 Brier 改善区间都完全低于0。
6. Balanced Bernoulli 的平均 confidence 为 91.20%，accuracy 为 90.80%，整体仅 overconfident 0.40 pp。
7. Balanced Bernoulli 相对普通 Bernoulli 的点估计变化为：Accuracy -1.00 pp、ECE -0.40 pp、Brier -0.001875。没有单独计算这两个方法之间的 paired bootstrap CI，因此不要把这些差异标注为 statistically significant。

## 8. 推荐绘图

### Figure A：ECE with uncertainty

- 横轴：Model
- 纵轴：ECE（%）
- Error bar：单模型 bootstrap 95% CI
- 强调 Base 和 Balanced Bernoulli

### Figure B：Paired ΔECE vs Base

- Forest plot
- 横轴：ΔECE，单位 percentage points
- 画 `x=0` 参考线
- 使用 paired bootstrap 95% CI
- 图注说明所有区间均跨0

### Figure C：Accuracy vs Mean Confidence

- 每个模型画两个并列点或 dumbbell
- 一个点表示 majority accuracy
- 一个点表示 mean confidence
- 两点之间的差表示整体 calibration bias

### Figure D：Brier score

- 柱状图或点图
- 越低越好
- 使用单模型 bootstrap 95% CI
- Balanced Bernoulli 为最低值

### Figure E：Reliability diagram

- 横轴：Confidence
- 纵轴：Empirical accuracy
- 参考线：`y=x`
- 每个模型使用 `calibration_plot_bundle.json` 中的 reliability points
- 点面积建议与该 confidence level 的题目数量成比例
- 低 confidence 区域样本较少，不建议进行平滑插值

## 9. 绘图注意事项

- JSON 中所有 rate、probability、ECE 和 gap 均以 `[0,1]` 比例保存；显示百分比时乘100。
- ECE 的绝对置信区间与 ΔECE 的 paired 置信区间含义不同，建议分成两张图。
- 不要将 consistency confidence 标注为模型的 exact probability of correctness。
- MCE 容易被小样本 bin 主导。例如 Balanced Bernoulli 的 MCE=0.375 来自 confidence=0.375 的6道题，不建议作为主图。
- Reliability diagram 必须体现每个点的样本量，否则低置信度小样本点可能造成误导。
- 不要混入此前只有30题的 AIME24 K=4 pilot；正式结论以本次 MATH-500 K=8 为准。

## 10. 配套文件

- `calibration_plot_bundle.json`：推荐给绘图 agent 的自包含数据文件。
- `summary.json`：完整机器可读统计结果。
- `model_summary.csv`：模型级结果。
- `reliability_bins.csv`：逐 ECE bin 结果。
- `problem_predictions.csv`：逐题 prediction、confidence 和 correctness。

