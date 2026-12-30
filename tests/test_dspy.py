from dataclasses import replace

import pytest

from regllm.graders import grade
from regllm.integrations.dspy import regllm_metric, to_examples
from regllm.schema import read_records


@pytest.fixture
def dspy(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    return pytest.importorskip("dspy")


@pytest.fixture
def record(fixtures_dir):
    item = read_records(fixtures_dir.parent / "xj.jsonl")[0]
    return replace(item, split="eval", metadata={**item.metadata, "position": "ships"})


def test_dspy_inputs_and_labels(dspy, record):
    train = replace(record, split="train", metadata={})
    (example,) = to_examples([train, record])
    assert dict(example.inputs()) == {"messages": record.messages}
    assert example.answer == record.reference
    assert example.record is record
    assert to_examples([record], split="train") == []


@pytest.mark.parametrize("answer", [None, "US Rule A", "Unknown"])
def test_dspy_grade_and_bootstrap(dspy, record, answer):
    from dspy.utils import DummyLM

    (example,) = to_examples([record])
    with dspy.context(lm=DummyLM([{"answer": answer or record.reference}])):
        pred = dspy.Predict("messages -> answer")(**example.inputs())
    assert pred.answer == (answer or record.reference)
    score = grade(record, pred.answer).score
    assert regllm_metric(example, pred) == score
    assert regllm_metric(example, pred, trace=[]) is (score >= 1)
    assert regllm_metric(example, pred, trace=[], fail_under=score) is True


@pytest.mark.parametrize("position", ["user-files", "fetch-for-user", "internal-only", None])
def test_dspy_restricted(dspy, record, position):
    item = replace(record, metadata={"position": position} if position else {})
    with pytest.raises(ValueError, match="allow_restricted"):
        to_examples([record, item])
    assert to_examples([item], allow_restricted=True)[0].record is item
