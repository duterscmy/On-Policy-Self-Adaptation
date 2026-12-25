import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_answer_calibration.py"
SPEC = importlib.util.spec_from_file_location("analyze_answer_calibration", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

answer_clusters = MODULE.answer_clusters
build_problem_rows = MODULE.build_problem_rows
metrics = MODULE.metrics
reliability_rows = MODULE.reliability_rows
load_samples = MODULE.load_samples


def sample(problem, index, answer, reward):
    return SimpleNamespace(
        prompt=problem,
        label="ground-truth",
        index=index,
        response=answer,
        reward=reward,
    )


def test_answer_clusters_group_equivalent_and_invalid_answers():
    clusters = answer_clusters(["42", "42", None, None, "43"])
    assert clusters == [[0, 1], [2, 3], [4]]


def test_modal_consistency_ece_and_generation_order_tie_break():
    samples = [
        sample("p1", 0, r"\boxed{1}", 1),
        sample("p1", 1, r"\boxed{1}", 1),
        sample("p1", 2, r"\boxed{1}", 1),
        sample("p1", 3, r"\boxed{2}", 0),
        sample("p2", 4, r"\boxed{3}", 0),
        sample("p2", 5, r"\boxed{3}", 0),
        sample("p2", 6, r"\boxed{4}", 1),
        sample("p2", 7, r"\boxed{4}", 1),
    ]
    rows = build_problem_rows(samples)
    assert [row["confidence"] for row in rows] == [0.75, 0.5]
    assert [row["correct"] for row in rows] == [1, 0]
    assert [row["tie"] for row in rows] == [False, True]

    result = metrics(rows, bins=10)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["mean_confidence"] == pytest.approx(0.625)
    assert result["ece"] == pytest.approx(0.375)
    assert result["brier"] == pytest.approx((0.25**2 + 0.5**2) / 2)


def test_confidence_one_is_in_last_bin():
    rows = [{"confidence": 1.0, "correct": 1.0}]
    bins = reliability_rows(rows, bins=10)
    assert bins[-1]["count"] == 1
    assert sum(row["count"] for row in bins) == 1


def test_inconsistent_rewards_for_same_answer_are_rejected():
    samples = [
        sample("p", 0, r"\boxed{1}", 1),
        sample("p", 1, r"\boxed{1}", 0),
    ]
    with pytest.raises(ValueError, match="inconsistent rewards"):
        build_problem_rows(samples)


def test_load_jsonl_samples(tmp_path):
    path = tmp_path / "samples.jsonl"
    row = {
        "index": 0,
        "prompt": [{"role": "user", "content": "question"}],
        "response": r"\boxed{42}",
        "label": "42",
        "reward": 1,
        "status": "completed",
    }
    path.write_text(json.dumps(row) + "\n")
    loaded = load_samples(path)
    assert len(loaded) == 1
    assert loaded[0].index == 0
    assert loaded[0].reward == 1
    assert loaded[0].status.value == "completed"
