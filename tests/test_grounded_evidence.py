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


def test_evidence_extracts_and_detects_conflicting_values():
    q = "Who married Alice?"
    sentences = [
        "Alice married Bob.",
        "Alice married Carol.",
        "Alice lived in Rome.",
    ]
    out = evidence.conflict_among(q, sentences, [0, 1])
    assert out["conflict"] and set(out["groups"]) == {"bob", "carol"}
    agree = evidence.conflict_among(q, sentences[:1], [0])
    assert not agree["conflict"]


def test_evidence_numeric_word_and_digit_agree():
    q = "How many boxes?"
    out = evidence.conflict_among(
        q, ["There are seven boxes.", "There are 7 boxes."], [0, 1])
    assert not out["conflict"] and set(out["groups"]) == {"7"}


def test_evidence_ignores_reference_numbers_and_prefers_question_unit():
    q = "How many days does Helen have to produce the records?"
    out = evidence.extract_answer_values(
        q, "Section 7 provides that Helen must produce the records within 14 days.")
    assert out == ["14"]
    # One candidate sentence containing two numbers is span ambiguity, not a
    # conflict between different candidate answers.
    no_conflict = evidence.conflict_among(
        "How many days?", ["Within 7 days or 14 days."], [0])
    assert not no_conflict["conflict"]
    # Multi-name candidates are span ambiguity, not competing single answers.
    multi = evidence.conflict_among(
        "Who was the mother of Jesus?",
        ["His mother Mary and Mary Magdalene stood by the cross.",
         "And Mary the wife of Cleophas stood there."], [0, 1])
    assert not multi["conflict"]


def test_evidence_quote_integrity_and_anchor_check():
    doc = "Alice married Bob."
    assert evidence.quote_valid("Alice married Bob.", doc)
    assert not evidence.quote_valid("Alice married Carol.", doc)
    assert evidence.missing_anchors("Who married Alice?", "Alice married Bob.") == []
    assert evidence.missing_anchors("Who married Alice?", "Carol left.") == ["Alice"]


def test_selection_resolves_conflict_with_nn_verifier_or_abstains():
    docs = ["Alice married Bob.", "Alice married Carol."]
    pool = spans(docs)
    policy = {"weights": [1.0, 1.0, 0.0, 0.0, 1.0], "threshold": 0.1,
              "conflict_margin": 0.5, "conflict_match": 0.5}
    selected, info = choose.selection(
        "Who married Alice?", docs, pool, _Reader(), _Ranker(),
        _verifier([3.0, -3.0]), weights=policy)
    assert selected == [0]
    assert info["decision"] == "top_only_verifier_evidence"
    assert info["evidence"]["conflict"]

    selected, info = choose.selection(
        "Who married Alice?", docs, pool, _Reader(), _Ranker(),
        _verifier([0.0, 0.0]), weights=policy)
    assert selected == []
    assert info["decision"] == "ambiguous_candidates"

    # Both candidates positively supported is an unresolved conflict, not a
    # license to pick the larger score.
    selected, info = choose.selection(
        "Who married Alice?", docs, pool, _Reader(), _Ranker(),
        _verifier([3.0, 1.0]), weights=policy)
    assert selected == []
    assert info["decision"] == "ambiguous_candidates"
