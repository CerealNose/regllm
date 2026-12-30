"""Local DSPy examples and scoring. Install regllm[dspy] to load examples."""

from __future__ import annotations

from typing import TYPE_CHECKING

from regllm.graders import grade
from regllm.schema import SPLITS, Record, record_position

if TYPE_CHECKING:
    from collections.abc import Iterable

    import dspy


def to_examples(
    records: Iterable[Record], *, split: str = "eval", allow_restricted: bool = False
) -> list[dspy.Example]:
    """Keep the full chat prompt as input and the reference and record as labels."""
    import dspy

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    examples = []
    for record in records:
        if record.split != split:
            continue
        if not allow_restricted and record_position(record) != "ships":
            raise ValueError(
                f"{record.id} is not shareable. Use allow_restricted=True for local use only."
            )
        example = dspy.Example(messages=record.messages, answer=record.reference, record=record)
        examples.append(example.with_inputs("messages"))
    return examples


def regllm_metric(
    example: dspy.Example, pred: dspy.Prediction, trace=None, *, fail_under: float = 1.0
) -> float | bool:
    """Score one prediction, or apply an inclusive threshold for bootstrapping."""
    if not 0 <= fail_under <= 1:
        raise ValueError("fail_under must be between 0 and 1")
    score = grade(example.record, pred.answer).score
    return score if trace is None else score >= fail_under
