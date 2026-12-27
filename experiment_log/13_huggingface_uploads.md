# 13 上传到 Hugging Face 的 checkpoint 和结果（2026-12-27）

下列 checkpoint 已上传到 Hugging Face 的私有模型仓库（账号名不记在这里），本地副本已删除。
格式是 Megatron `torch_dist`，只含模型权重；仓库根目录可直接作为 `--load` 路径。
每个文件的大小和 SHA-256 在 `hf_checkpoint_manifest.json` 和 `hf_checkpoint_manifest_topk.json`，上传后已逐个比对。

| 仓库名 | 本地输出目录 | step |
|---|---|---:|
| `qwen3-1.7b-opd-vanilla-teacher-qwen3-8b-dapo-step59` | `outputs/qwen3-1.7b-qwen3-8b-dapo-opd-vanilla-60-s1234-avg8` | 59 |
| `qwen3-1.7b-opd-bernoulli-teacher-qwen3-8b-dapo-step119` | `outputs/qwen3-1.7b-qwen3-8b-dapo-opd-bernoulli-60-s1234-avg8` | 119 |
| `deepseek-r1-distill-qwen-1.5b-opd-vanilla-teacher-deepseek-r1-distill-qwen-7b-step99` | `outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-vanilla-thinking-200-s1234-avg16` | 99 |
| `deepseek-r1-distill-qwen-1.5b-opd-bernoulli-teacher-deepseek-r1-distill-qwen-7b-step299` | `outputs/deepseek-r1-distill-qwen1p5b-to-qwen7b-bernoulli-thinking-200-s1234-avg16` | 299 |
| `deepseek-r1-distill-qwen-1.5b-opd-vanilla-teacher-skywork-or1-math-7b-step159` | `outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-vanilla-thinking-200-s1234-avg16` | 159 |
| `deepseek-r1-distill-qwen-1.5b-opd-bernoulli-teacher-skywork-or1-math-7b-step199` | `outputs/deepseek-r1-distill-qwen1p5b-to-skywork-or1-math7b-bernoulli-thinking-200-s1234-avg16` | 199 |
| `qwen3-1.7b-opd-topk-forward-kl-k32-teacher-qwen3-4b-step39` | `outputs/qwen3-1.7b-opd-topk-forward-kl-k32-all-40-s1234` | 39 |
| `qwen3-1.7b-opd-topk-forward-kl-k32-teacher-qwen3-4b-step79` | `outputs/qwen3-1.7b-opd-topk-forward-kl-k32-all-200-s1234` | 79 |
| `qwen3-1.7b-opd-topk-reverse-kl-k32-teacher-qwen3-4b-step99` | `outputs/qwen3-1.7b-opd-topk-reverse-kl-k32-all-200-s1234` | 99 |

拉取：`hf download <账号>/<仓库名> --local-dir <目录>`。转成 transformers 格式用 `tools/convert_torch_dist_to_hf.py`。

本地仍保留的 checkpoint：主设置的 Vanilla step 119、Bernoulli step 39（都在 `model_only_hf/` 下），以及只训练 p_S>0.9 的 Bernoulli step 59。

`results/` 整个目录上传到私有数据集仓库 `opd-eval-rollouts`（任务 7415313），本地不删。

脚本：`scripts/upload_checkpoints_to_hf.py`、`scripts/upload_results_to_hf.py`。
