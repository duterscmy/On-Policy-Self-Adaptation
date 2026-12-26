# Bernoulli seed 1234, step 39: max-length 38,912 evaluation

- Student: Qwen3-1.7B, no-thinking
- Teacher used during training: Qwen3-4B-Instruct-2507
- Training run: `qwen3-1.7b-opd-bernoulli-all-700-4b`
- Selected checkpoint: step 39 (best AIME24 Avg@32 checkpoint)
- Evaluation sampling: temperature 0.7, top-p 0.8, top-k 20, rollout seed 42
- Maximum response length: 38,912 tokens
- Native model context window: 40,960 tokens
- Repeats: 32 for AIME24, AIME25, HMMT25, and AMC23; 4 for MATH500
- Resources per dataset: 1 actor GPU + 1 rollout GPU
- Each dataset has its own result directory and resumable progress dump. Existing 32k results are not modified.
