from types import SimpleNamespace

from organ.grounded import choose, loop, neural
from organ.grounded import span as span_mod


def test_unknown_question_low_compat_is_neutral(monkeypatch):
    monkeypatch.setattr(span_mod, "sentence_score", lambda q, s: 0.0)
    assert neural.wanted(
        "What did Jesus do at the wedding in Cana?",
        "The device requires five litres of oil every seven days.") == 0.0
    monkeypatch.setattr(span_mod, "sentence_score", lambda q, s: 0.9)
    assert neural.wanted(
        "What did Jesus do at the wedding in Cana?",
        "Jesus turned the water into wine.") == 0.8


def test_year_span_is_date_and_time():
    sentence = "In 1896, the university affiliated with Shimer College."
    types = neural._span_types(sentence)
    assert "date" in types and "time" in types
    assert neural.wanted("What year did the university team up with Shimer College?",
                         sentence) == 1.0


def test_selection_exposes_scored_gate_info():
    rows = [[0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]
    policy = choose.resolve_policy(
        {"weights": [0.0, 0.0, 0.0, 1.0, 0.0], "threshold": 0.9})
    selected, info = choose.select_candidates(
        "Who is there?", rows, ["a", "b"], policy)
    assert selected == []
    assert info["threshold"] == 0.9
    assert info["scored"]
    assert info["scored"][0][0] < 0.9


def test_loop_search_reports_gate_probability_reason():
    class _Reader:
        max_length = 384
        tokenizer = None

        def answer(self, question, contexts, emit_best=False):
            return [SimpleNamespace(margin=-2.0, start=0) for _ in contexts]

    class _LowRanker:
        def __call__(self, question, texts):
            return [-10.0 for _ in texts]

    class _Verifier:
        def __call__(self, question, texts):
            return [0.0 for _ in texts]

    class _Docs:
        last_tables = False

        def __call__(self, query):
            return [("### doc\nZed is the owner.", "doc")]

    st = loop.State(question="Who owns the Zed dataset?", names=["Zed"])
    move = loop.Move(0, "search", st.question, "the question as asked")
    loop._do(st, move, _Docs(), (_Reader(), _LowRanker(), _Verifier()))
    assert move.outcome.startswith("fail: best candidate probability")
    assert "below threshold" in move.outcome


def test_loop_quote_maps_sentence_index_to_document(monkeypatch):
    from organ.grounded import choose

    docs = [
        ("### a\nAlpha beta. Gamma delta.", "a"),
        ("### b\nEpsilon zeta.", "b"),
    ]
    sentences = ["Alpha beta.", "Gamma delta.", "Epsilon zeta."]
    monkeypatch.setattr(
        choose, "selection",
        lambda *args, **kwargs: ([2], {"sentences": sentences}))
    out = loop._quote("Who?", docs, (None, None, None), [])
    assert len(out) == 1
    assert out[0][0] == "Epsilon zeta."
    assert out[0][1] == "b"


def test_loop_quote_real_selection_maps_second_document():
    class _Reader:
        max_length = 384
        tokenizer = None

        def answer(self, question, contexts, emit_best=False):
            return [
                SimpleNamespace(margin=12.0 if "Gamma" in text else -2.0, start=0)
                for text in contexts
            ]

    class _Ranker:
        def __call__(self, question, texts):
            return [8.0 if "Gamma" in text else -10.0 for text in texts]

    class _Verifier:
        def __call__(self, question, texts):
            return [12.0 if "Gamma" in text else -12.0 for text in texts]

    docs = [
        ("### a\nAlpha beta.", "a"),
        ("### b\nGamma delta.", "b"),
    ]
    out = loop._quote("What color is gamma?", docs,
                      (_Reader(), _Ranker(), _Verifier()), [])
    assert len(out) == 1
    assert out[0][0] == "Gamma delta."
    assert out[0][1] == "b"
