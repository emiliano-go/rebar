from organ.grounded import compat, neural, span
from organ.grounded import choose
from organ.grounded.choose import select_candidates


def test_compat_model_and_span_features():
    assert compat.available()
    q = "What did Jesus do at the wedding in Cana?"
    good = "Jesus turned the water into wine at the wedding in Cana."
    bad = "The device requires five litres of oil every seven days."
    assert compat.probability(q, good, "") > compat.probability(q, bad, "")
    x = compat.features(q, good, good)
    assert x.ndim == 1 and x.size > 0


def test_span_candidates_cover_entity_number_action_definition():
    assert any(t == "Sherlock Holmes" for t, _ in span.candidate_spans(
        "In 1887, Sherlock Holmes lived at 221B Baker Street."))
    assert any("forty days" in t for t, _ in span.candidate_spans(
        "And the rain was upon the earth forty days and forty nights."))
    action, score = span.best_span(
        "What did Jesus do at the wedding in Cana?",
        "Jesus turned the water into wine at the wedding in Cana.")
    assert action and score is not None and "turned" in action.lower()
    defn, _ = span.best_span(
        "What is the definition of faith?",
        "Now faith is the substance of things hoped for, the evidence of things not seen.")
    assert defn and "substance" in defn.lower()


def test_unknown_question_shape_uses_compatibility_and_leadin_cues():
    assert neural._question_types("On what day did God create man?") == ("date", "time")
    good = "Jesus turned the water into wine at the wedding in Cana."
    bad = "The device requires five litres of oil every seven days."
    assert neural.wanted("What did Jesus do at the wedding in Cana?", good) > neural.wanted(
        "What did Jesus do at the wedding in Cana?", bad)
    assert neural._question_types("Why did this happen?") == ()
    assert neural.wanted("Why did this happen?", "Because it rained.") == 0.0


def test_compat_rerank_breaks_chooser_tie_without_changing_threshold(monkeypatch):
    monkeypatch.setattr(choose, "same_answer", lambda q, a, b: True)
    rows = [[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
    sentences = ["sentence a", "sentence b"]
    policy = {"weights": [1.0, 0.5, 0.5, 0.5, 0.5], "threshold": 0.1,
              "conflict_margin": 0.5}
    selected, info = select_candidates(
        "question?", rows, sentences, policy,
        compat=lambda q, s: 0.1 if s == "sentence a" else 0.9)
    assert selected[0] == 1
    assert info["decision"] in {"single", "top_only_conflict", "top_only_verifier", "agree"}
