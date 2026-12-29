"""Synthetic tests for the grounded chooser diagnostic and funnel."""
from __future__ import annotations

from dataclasses import dataclass

from organ.grounded import choose
from organ.grounded.choose import number_tokens, numbers, wanted
from organ.grounded.funnel import trace_chooser
from organ.grounded.quote import spans


@dataclass
class _Answer:
    start: int
    margin: float


class _FakeReader:
    def __init__(self, needle: str = "due", margin: float = 8.0):
        self.needle = needle
        self.margin = margin

    def answer(self, question, texts):
        return [_Answer(0, self.margin) if self.needle in text else None
                for text in texts]


class _FakeRanker:
    def __init__(self, needle: str = "due"):
        self.needle = needle

    def __call__(self, question, sentences):
        return [6.0 if self.needle in sentence else -2.0
                for sentence in sentences]


class _FakeVerifier:
    def __init__(self, needle: str = "due", score: float = 5.0):
        self.needle = needle
        self.score = score

    def __call__(self, question, sentences):
        return [self.score if self.needle in sentence else -1.0
                for sentence in sentences]


def _docs():
    return [
        "Invoice A1 is from Ana.",
        "Invoice A1 is due on 3 May.",
        "Flight B2 leaves at 10:30.",
    ]


def _weights():
    return {"weights": [2.0, 0.5, 0.5, -3.0, 1.0], "threshold": 0.4}


def test_number_tokens_normalize_hyphen_words_and_digits():
    assert number_tokens("It contains sixty-five boxes.") == ["65"]
    assert number_tokens("There are twenty two boxes.") == ["22"]
    assert number_tokens("There are 42 boxes.") == ["42"]
    assert number_tokens("on the third day") == []
    assert "65" in numbers("sixty-five")
    assert number_tokens("Order A12 has 5 items.") == ["5"]
    assert number_tokens("Invoice A1 is from Ana.") == []
    assert wanted("How many boxes?", "Invoice A1 is from Ana.") == -1.0


def test_sentence_initial_proper_names_count():
    assert wanted("Who approved invoice A1?", "Marta approved invoice A1.") == 1.0
    assert wanted("Where does flight B2 land?", "Porto is the destination.") == 1.0
    assert wanted("Who approved invoice A1?", "It was approved yesterday.") == -0.5


def test_funnel_trace_reports_gold_sentence_passing_all_gates():
    trace = trace_chooser(
        "When is invoice A1 due?", _docs(), _FakeReader(), _FakeRanker(),
        _FakeVerifier(), is_gold=lambda s: "due on 3 May" in s,
        weights=_weights())
    assert trace.gold_indices == (1,)
    assert trace.gold_shortlist == (1,)
    assert trace.gold_read == (1,)
    assert trace.gold_reader == (1,)
    assert trace.probability_candidates == (1,)
    assert trace.selected == (1,)
    assert trace.conflict["decision"] == "single"
    assert trace.verdict == "right"


def test_funnel_trace_reports_declined_below_probability_cut():
    trace = trace_chooser(
        "When is invoice A1 due?", _docs(), _FakeReader(), _FakeRanker(),
        _FakeVerifier(score=1.0), is_gold=lambda s: "due on 3 May" in s,
        weights={"weights": [0.0, 0.0, 0.0, -10.0, 0.0], "threshold": 0.4})
    assert trace.gold_reader == (1,)
    assert trace.probability_candidates == ()
    assert trace.selected == ()
    assert trace.verdict == "declined"


def test_funnel_trace_reports_wrong_sentence_selected():
    trace = trace_chooser(
        "When is invoice A1 due?", _docs(), _FakeReader(), _FakeRanker(),
        _FakeVerifier(), is_gold=lambda s: "10:30" in s,
        weights=_weights())
    assert trace.gold_indices == (2,)
    assert trace.selected == (1,)
    assert trace.verdict == "wrong"


def test_shortlist_and_features_are_deterministic_for_small_docs():
    docs = _docs()
    pool = spans(docs)
    assert choose.shortlist("invoice due", [docs[s.src][s.start:s.start + s.length]
                                            for s in pool]) == [0, 1, 2]
    rows = choose.features("When is invoice A1 due?", docs, pool,
                           _FakeReader(), _FakeRanker(), _FakeVerifier())
    assert len(rows) == 3 and all(len(row) == 5 for row in rows)


def test_wanted_generalizes_types_and_unknown_is_neutral():
    assert wanted("Who approved invoice A1?", "It was approved by Marta.") == 1.0
    assert wanted("Who approved invoice A1?", "It was approved yesterday.") == -0.5
    assert wanted("Where does flight B2 land?", "It lands in Porto.") == 1.0
    assert wanted("How many boxes are in parcel A1?", "It contains sixty boxes.") == 1.0
    assert wanted("Why did this happen?", "Because it rained.") == 0.0


def test_wanted_uses_answer_spans_not_whole_sentence_type():
    assert wanted("Who created the heavens and the earth?",
                  "In the beginning God created the heaven and the earth.") == 1.0
    assert wanted("What river did Naaman wash in?",
                  "And he went down, and dipped himself seven times in Jordan.") == 1.0
    assert wanted("Where did Abraham go when he left Haran?",
                  "And Abram was seventy and five years old when he departed out of Haran.") == 1.0
    assert wanted("How many days did it rain?",
                  "And the rain was upon the earth forty days and forty nights.") == 1.0


def test_non_shortlisted_sentences_keep_type_feature():
    docs = [f"Document {i} is on {i} May." for i in range(1, 61)]
    pool = spans(docs)
    sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
    short = set(choose.shortlist("When is document 1 due?", sentences))
    assert len(short) < len(docs)
    rows = choose.features(
        "When is document 1 due?", docs, pool, _FakeReader(needle="none"),
        _FakeRanker(needle="none"), _FakeVerifier())
    assert all(row[2] == 1.0 for row in rows)


def test_select_candidates_conflict_agreement_duplicates_and_fallback(monkeypatch):
    stated = {"seven": "7", "7": "7", "eight": "8"}
    monkeypatch.setattr(choose, "same_answer", lambda q, a, b: len(
        {v for s in (a, b) for k, v in stated.items() if k in s}) < 2)
    rows = [[2.0, 2.0, 1.0, 0.0, 1.0],
            [2.0, 1.0, 1.0, 0.0, 1.0]]
    items = ["There are seven boxes.", "There are eight boxes."]
    base = {"weights": [1.0, 1.0, 0.0, 0.0, 0.0], "threshold": 0.1}
    selected, info = choose.select_candidates(
        "How many boxes?", rows, items, base | {"conflict_margin": 0.5})
    assert selected == [] and info["decision"] == "conflict_none"
    selected, info = choose.select_candidates(
        "How many boxes?", rows, items, base | {"conflict_margin": 0.5},
        verifier=lambda q, ss: [6.0])
    assert selected == [0] and info["decision"] == "top_only_verifier"
    selected, info = choose.select_candidates(
        "How many boxes?", rows, items, base | {"conflict_margin": 0.01})
    assert selected == [0] and info["decision"] == "top_only_conflict"

    agreement = ["There are seven boxes.", "There are 7 boxes."]
    selected, info = choose.select_candidates(
        "How many boxes?", rows, agreement, base | {"conflict_margin": 0.5})
    assert selected == [0, 1] and info["decision"] == "agree"

    dup_rows = [[2.0, 2.0, 1.0, 0.0, 1.0],
                [2.0, 2.0, 1.0, 0.0, 1.0],
                [2.0, 1.0, 1.0, 0.0, 1.0]]
    dup_items = ["There are seven boxes.", "There are seven boxes.",
                 "There are eight boxes."]
    selected, info = choose.select_candidates(
        "How many boxes?", dup_rows, dup_items, base | {"conflict_margin": 0.5})
    assert selected == []
    assert info["probability_candidates"] == (0, 2)


def test_two_explanations_are_quoted_together(monkeypatch):
    monkeypatch.setattr(choose, "same_answer", lambda q, a, b: False)
    rows = [[2.0, 2.0, 1.0, 0.0, 1.0], [2.0, 1.0, 1.0, 0.0, 1.0]]
    policy = {"weights": [1.0, 1.0, 0.0, 0.0, 0.0], "threshold": 0.1, "conflict_margin": 0.5}
    selected, info = choose.select_candidates(
        "Why did it happen?", rows, ["Because A.", "Because B."], policy)
    assert selected == [0, 1] and info["decision"] == "both_no_tokens"


def test_neural_runtime_modules_use_no_regular_expressions():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for rel in ("organ/grounded/neural.py", "organ/grounded/choose.py",
                "organ/document_map.py", "organ/grounded/concept.py"):
        source = (root / rel).read_text()
        assert "import re" not in source
        for token in ("re.compile(", "re.find", "re.sub(", "re.split(",
                      "re.search(", "re.match(", "re.fullmatch("):
            assert token not in source, (rel, token)
