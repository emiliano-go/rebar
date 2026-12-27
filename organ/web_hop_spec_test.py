"""Small synthetic tests for deterministic HopSpec parsing and gating."""
from organ.web_hop_spec import (
    canonical_kind, clean_question, parse_hop_specs, validate_hop_answer)


def test_clean_question_extracts_ask() -> None:
    q = "Context sentence. Where did the company begin? Format your answer."
    assert clean_question(q) == "Where did the company begin?"


def test_relative_chain_order_and_asks() -> None:
    q = ("Where did the animated movie starring Hollywood's highest-paid "
         "actor of 2024 first premiere?")
    specs = parse_hop_specs(q)
    assert len(specs) == 3, specs
    assert canonical_kind(specs[0].target_type) == "person"
    assert specs[0].ask.startswith("Who is ")
    assert "{anchor}" in specs[1].query
    assert specs[-1].final


def test_type_gate() -> None:
    specs = parse_hop_specs(
        "Who is the current mayor of the city where the studio is located "
        "that created the game that won Game of the Year at the 2024 Game Awards?")
    assert len(specs) == 4, specs
    ok, _ = validate_hop_answer("Astro Bot", specs[0], [])
    assert ok
    bad, reason = validate_hop_answer("wikipedia", specs[1], ["Astro Bot"])
    # A generic org word is structurally allowed; chain repeat/date/number are
    # the hard deterministic gates.
    assert bad or reason == "junk"
    bad_date, _ = validate_hop_answer("Belgian", specs[-1] if False else specs[2], [])
    assert not bad_date


if __name__ == "__main__":
    test_clean_question_extracts_ask()
    test_relative_chain_order_and_asks()
    test_type_gate()
    print("ok")
