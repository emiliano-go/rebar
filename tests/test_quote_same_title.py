"""Sources may share a title (sentences of one page, chunks of one file): each quote is checked
against its own text."""
from organ.grounded import engine


def test_a_quote_from_the_first_of_two_same_titled_sources_is_kept():
    out = engine.from_spans("What is the chemical symbol for gold?",
                            [("The chemical symbol for gold is Au, from the Latin aurum.", "Gold"),
                             ("Gold prices rose 3 percent in 2024.", "Gold")])
    assert out["status"] == "done", out["why"]
    assert "Au" in out["value"]
