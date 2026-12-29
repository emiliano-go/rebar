"""Wording is for the models to judge: a sentence is not refused for using another form of the
question's verb, and sentences that agree do not cancel out."""
from organ.grounded import engine


def test_another_form_of_the_verb_still_answers():
    out = engine.from_spans("Who wrote Don Quixote?",
                            [("Don Quixote was written by Miguel de Cervantes, a Spanish novelist.", "Don Quixote")])
    assert out["status"] == "done", out["why"]
    assert "Cervantes" in out["value"]


def test_a_quote_about_something_else_is_no_answer():
    spans = [("The Blue Heron is a survey vessel built in 1970.", "blue_heron.txt"),
             ("She displaces 8700 tonnes and carries a crew of 25.", "teal_wren.txt")]
    out = engine.from_spans("How many tonnes does the Blue Heron displace?", spans)
    assert "8700" not in out["value"]
