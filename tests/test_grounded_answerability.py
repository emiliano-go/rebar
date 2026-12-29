from dataclasses import dataclass

from organ.grounded import answerability, choose
from organ.grounded.quote import spans


@dataclass
class _Answer:
    start: int
    margin: float


class _Reader:
    def __init__(self, margin):
        self.margin = margin

    def answer(self, question, contexts, emit_best=False):
        return [_Answer(0, self.margin) for _ in contexts]


class _Ranker:
    def __init__(self, score):
        self.score = score

    def __call__(self, question, texts):
        return [self.score for _ in texts]


class _Verifier:
    def __init__(self, score):
        self.score = score

    def __call__(self, question, texts):
        return [self.score for _ in texts]


def test_answerability_artifact_has_expected_features_and_threshold():
    model = answerability.load_model()
    assert tuple(model["features"]) == answerability.FEATURES
    assert 0.0 < float(model["threshold"]) < 1.0
    assert model["source"].endswith("hard_chooser_features.jsonl")


def test_strong_evidence_is_answerable_and_weak_evidence_is_not():
    strong = answerability.assess(
        "Who married Alice?", ["Alice married Bob."],
        [[8.0, 8.0, 1.0, 1.0, 2.0]], [1.0, 1.0, 0.0, 0.0, 1.0])
    assert strong["answerable"]
    weak = answerability.assess(
        "Who owns the Zed dataset?", ["A different sentence."],
        [[-2.0, -10.0, 0.0, 1.0, 0.0]], [1.0, 1.0, 0.0, 0.0, 1.0])
    assert not weak["answerable"]


def test_selection_uses_passage_gate_not_sentence_threshold_only():
    docs = ["Alice married Bob."]
    policy = {"weights": [1.0, 1.0, 0.0, 0.0, 1.0], "threshold": 0.99,
              "conflict_margin": 0.5, "conflict_match": 0.5}
    selected, info = choose.selection(
        "Who married Alice?", docs, spans(docs), _Reader(2.0), _Ranker(2.0),
        _Verifier(1.0), weights=policy)
    assert selected == [0]
    assert info["answerability"]["answerable"]

    selected, info = choose.selection(
        "Who owns the Zed dataset?", docs, spans(docs), _Reader(-2.0), _Ranker(-10.0),
        _Verifier(0.0), weights=policy)
    assert selected == []
    assert info["decision"] == "passage_unanswerable"


def test_deterministic_validated_fallback_recovers_low_nn_scores():
    policy = {"weights": [1.0, 0.0, 0.0, 0.0, 0.0], "threshold": 0.1,
              "conflict_margin": 0.5, "conflict_match": 0.5}
    selected, info = choose.select_from_features(
        "Who married Alice?", ["Alice married Bob."], [[-2.0, -10.0, -1.0, 1.0, 0.0]],
        policy)
    assert selected == [0]
    assert info["decision"] == "deterministic_validated_fallback"
    assert not info["answerability"]["answerable"]
