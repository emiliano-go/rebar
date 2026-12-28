import pytest

from organ.graph.memory_turn import MemoryTurn, statement_of
from organ.internal.fact_recall import Reading, StatementStore


def reader(table):
    """Fake reader: answers only when (question, context) is in the table."""
    def read(question, contexts):
        return [Reading(table[(question, c)], 9.0) if (question, c) in table else None
                for c in contexts]
    return read


def turn(table):
    r = reader(table)
    return MemoryTurn(StatementStore(primary=r, secondary=r))


def test_only_statements_about_the_author_are_saved():
    assert statement_of("my dog is called Biscuit, remember that") == "my dog is called Biscuit"
    assert statement_of("remember that my sister is Maria") == "my sister is Maria"
    assert statement_of("i live in leeds btw") == "i live in leeds btw"
    for other in ("add bananas to my shopping list", "what is my name", "who is my doctor?",
                  "Generate the session title", "hello there"):
        assert statement_of(other) is None, other


def test_save_then_ask_answers_with_a_span_of_the_stored_sentence():
    t = turn({("whats my dogs name", "my dog is called Biscuit"): "Biscuit"})
    saved = t.handle("my dog is called Biscuit, remember that")["text"]
    assert "My dog is called Biscuit" in saved, saved
    reply = t.handle("whats my dogs name")
    assert reply["text"].startswith("Biscuit.") and reply["sources"] == ["memory:stmt_1"]


def test_unknown_question_is_left_to_the_normal_path():
    t = turn({})
    t.handle("my sister is Maria")
    assert t.handle("when is my meeting") is None
    assert t.handle("add milk to the list") is None


def test_correction_changes_nothing_until_yes():
    t = turn({})
    t.handle("my fav color is green")
    asked = t.handle("actually my fav color is blue now, i changed my mind")
    assert asked["status"] == "pending_confirm" and len(t.memory.list_all()) == 1
    assert t.memory.list_all()[0].text == "my fav color is green"
    assert "My fav color is blue" in t.handle("yes")["text"]
    assert [s.text for s in t.memory.list_all()] == ["my fav color is blue"]


def test_list_and_secret():
    t = turn({})
    assert t.handle("my password is hunter2abc")["status"] == "blocked"
    t.handle("i live in Leeds")
    assert "- I live in Leeds" in t.handle("what do u know about me?")["text"]
