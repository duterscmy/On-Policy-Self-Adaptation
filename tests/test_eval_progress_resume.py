import asyncio
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from slime.rollout import sglang_rollout
from slime.rollout.sglang_rollout import _eval_progress_path, _load_eval_progress, _save_eval_progress
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.types import Sample


def test_eval_progress_round_trip(tmp_path):
    args = Namespace(
        debug_eval_checkpoint_interval=8,
        save_debug_rollout_data=str(tmp_path / "{rollout_id}.pt"),
    )
    path = _eval_progress_path(args, 0, "aime24")
    assert path == tmp_path / "eval_0.aime24.progress.pt"

    samples = [
        Sample(index=3, response="three", reward=0.0, status=Sample.Status.TRUNCATED),
        Sample(index=1, response="one", reward=1.0, status=Sample.Status.COMPLETED),
    ]
    _save_eval_progress(
        path,
        rollout_id=0,
        dataset_name="aime24",
        expected_num_samples=8,
        samples=samples,
    )
    restored = _load_eval_progress(
        path,
        rollout_id=0,
        dataset_name="aime24",
        expected_num_samples=8,
    )

    assert [sample.index for sample in restored] == [1, 3]
    assert restored[0].response == "one"
    assert restored[1].status is Sample.Status.TRUNCATED


def test_eval_progress_rejects_mismatched_run(tmp_path):
    path = tmp_path / "eval_0.aime24.progress.pt"
    _save_eval_progress(
        path,
        rollout_id=0,
        dataset_name="aime24",
        expected_num_samples=8,
        samples=[Sample(index=0, status=Sample.Status.COMPLETED)],
    )

    with pytest.raises(ValueError, match="expected_num_samples"):
        _load_eval_progress(
            path,
            rollout_id=0,
            dataset_name="aime24",
            expected_num_samples=16,
        )


def test_eval_progress_disabled_without_interval(tmp_path):
    args = Namespace(
        debug_eval_checkpoint_interval=0,
        save_debug_rollout_data=str(tmp_path / "{rollout_id}.pt"),
    )
    assert _eval_progress_path(args, 0, "aime24") is None


def test_eval_rollout_resumes_only_missing_indices(tmp_path, monkeypatch):
    args = Namespace(
        group_rm=False,
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs={},
        hf_checkpoint="fake-model",
        disable_thinking=True,
        eval_max_prompt_len=None,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_min_new_tokens=None,
        debug_eval_checkpoint_interval=1,
        save_debug_rollout_data=str(tmp_path / "{rollout_id}.pt"),
        sglang_enable_deterministic_inference=False,
        eval_reward_key=None,
        reward_key=None,
    )
    dataset_cfg = EvalDatasetConfig(
        name="aime24",
        path="fake.jsonl",
        n_samples_per_eval_prompt=2,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        max_response_len=32768,
    )
    cache_key = dataset_cfg.cache_key + (
        args.hf_checkpoint,
        args.apply_chat_template,
        None,
        json.dumps(args.apply_chat_template_kwargs, sort_keys=True),
        args.disable_thinking,
    )
    monkeypatch.setitem(
        sglang_rollout.EVAL_PROMPT_DATASET,
        cache_key,
        SimpleNamespace(samples=[Sample(prompt="question", label="answer")]),
    )

    progress_path = _eval_progress_path(args, 0, dataset_cfg.name)
    _save_eval_progress(
        progress_path,
        rollout_id=0,
        dataset_name=dataset_cfg.name,
        expected_num_samples=2,
        samples=[Sample(index=0, reward=0.0, status=Sample.Status.TRUNCATED)],
    )

    generated_indices = []

    async def fake_generate_and_rm(_args, sample, sampling_params, evaluation=False):
        generated_indices.append(sample.index)
        sample.reward = 1.0
        sample.status = Sample.Status.COMPLETED
        return sample

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", fake_generate_and_rm)
    result = asyncio.run(sglang_rollout.eval_rollout_single_dataset(args, 0, dataset_cfg))

    assert generated_indices == [1]
    assert [sample.index for sample in result["aime24"]["samples"]] == [0, 1]
    assert result["aime24"]["truncated"] == [True, False]
