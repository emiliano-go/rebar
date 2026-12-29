from dataclasses import dataclass

from organ.grounded import choose, evidence
from organ.grounded.quote import spans


@dataclass
class _Answer:
    start: int
    margin: float


class _Reader:
    def answer(self, question, texts):
        return [_Answer(0, 8.0) for _ in texts]


class _Ranker:
    def __call__(self, question, texts):
        return [8.0 for _ in texts]


def _verifier(scores):
    def run(question, texts):
        return list(scores[:len(texts)])
    return run


def test_evidence_quote_integrity_and_anchor_check():
    doc = "Alice married Bob."
    assert evidence.quote_valid("Alice married Bob.", doc)
    assert not evidence.quote_valid("Alice married Carol.", doc)
    assert evidence.missing_anchors("Who married Alice?", "Alice married Bob.") == []
    assert evidence.missing_anchors("Who married Alice?", "Carol left.") == ["Alice"]
