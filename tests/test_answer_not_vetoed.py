"""Wording is for the models to judge: a sentence is not refused for using another form of the
question's verb, and sentences that agree do not cancel out."""
from organ.grounded import engine


def test_another_form_of_the_verb_still_answers():
    out = engine.from_spans("Who wrote Don Quixote?",
                            [("Don Quixote was written by Miguel de Cervantes, a Spanish novelist.", "Don Quixote")])
    assert out["status"] == "done", out["why"]
    assert "Cervantes" in out["value"]
