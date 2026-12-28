"""The looped graph's deterministic checks: names, conflicts, and last-resort moves."""
from organ.grounded import loop


def test_question_openers_are_not_names():
    assert loop.anchors("Between Lizitu and Delilo, which licence is more expensive?") == ["Lizitu", "Delilo"]


def test_same_claim_with_another_value_is_a_conflict():
    quoted = "The Momoke dataset is owned by Priya Nuvudu."
    docs = [(quoted, "a.txt"), ("Ines Kizala owns the Momoke dataset.", "b.txt")]
    assert loop._conflict(quoted, ["Momoke"], docs) == "Ines Kizala owns the Momoke dataset."


def test_other_claims_about_the_name_are_no_conflict():
    quoted = "The Bapo service costs 50 euros a month."
    docs = [("The Bapo service costs 600 euros a year.", "a.txt"),
            ("The Bapo service was audited by Tom Reku.", "b.txt"),
            ("The Bapo service costs 50 euros a month.", "c.txt")]
    assert loop._conflict(quoted, ["Bapo"], docs) is None


def test_the_picker_never_sees_ask_or_decline_while_a_move_can_answer():
    seen = []

    def picker(state, cands, want=None):
        seen.append([c.kind for c in cands])
        return cands[0], "spy"

    loop.run("Who owns the Zed dataset?", lambda q: [], (None, None, None), picker=picker)
    assert seen and all("ask" not in k and "decline" not in k for k in seen)


def test_adjacent_capitals_are_one_name():
    assert loop.anchors("Is Visual Studio or Sublime Text more expensive?") == ["Visual Studio", "Sublime Text"]


def test_an_opening_word_the_documents_never_capitalise_inside_is_no_name():
    docs = [("The Zed dataset is large. Ask Tom about it.", "a.txt")]
    assert loop._names("Quién owns the Zed dataset?", docs) == ["Zed"]
    assert loop._names("Tom owns what?", docs) == ["Tom"]


def test_a_missing_fact_is_declined_without_asking_or_leaking_status():
    res = loop.run("Who owns the Zed dataset?", lambda q: [], (None, None, None))
    assert res.status == "decline"
    assert "ok" not in res.value.split() and "fail" not in res.value and "Which one" not in res.value
