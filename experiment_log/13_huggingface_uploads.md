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

主设置的三个 checkpoint 随后也上传并删除了本地副本（清单 `hf_checkpoint_manifest_main.json`）：

| 仓库名 | 本地输出目录 | step | 格式 |
|---|---|---:|---|
| `qwen3-1.7b-opd-bernoulli-highconf-p0.9-teacher-qwen3-4b-step59` | `outputs/qwen3-1.7b-opd-highconf-p0p9-validnorm-bernoulli-100-s1234-avg8` | 59 | Megatron torch_dist |
| `qwen3-1.7b-opd-vanilla-teacher-qwen3-4b-step119` | `outputs/qwen3-1.7b-opd-vanilla-all-700-4b` | 119 | transformers safetensors |
| `qwen3-1.7b-opd-bernoulli-teacher-qwen3-4b-step39` | `outputs/qwen3-1.7b-opd-bernoulli-all-700-4b` | 39 | transformers safetensors |

Vanilla 和 Bernoulli 这两个是 transformers 格式，可直接用 `from_pretrained` 加载；要在 Slime 里评测或续训，用 `tools/convert_hf_to_torch_dist.py` 转回。

至此本地不再保留任何训练得到的 checkpoint。基础模型只保留转换后的 `models/Qwen3-1.7B_torch_dist`；
`Qwen3-1.7B` 和 `Qwen3-4B-Instruct-2507` 的本地副本与 Hugging Face 上的公开版本逐文件一致，已删除，需要时重新下载。

`results/` 整个目录已上传到私有数据集仓库 `opd-eval-rollouts`（任务 7415313，951 个文件逐个比对内容哈希），本地副本已删除。

脚本：`scripts/upload_checkpoints_to_hf.py`、`scripts/upload_results_to_hf.py`。
