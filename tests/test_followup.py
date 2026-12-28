"""A description inside a question is answered first, and the question is asked again."""
import pytest

from organ.graph import big_loop as B
from organ.graph.followup import decompose


@pytest.mark.parametrize("question, inner, outer", [
    ("How tall is the tower that Gustave Eiffel built?",
     "Which tower is the one that Gustave Eiffel built?", "How tall is {value}?"),
    ("What is the population of the country where Marie Curie was born?",
     "Which country is the one where Marie Curie was born?", "What is the population of {value}?"),
    ("Who is the wife of the man who directed Jaws?",
     "Which man is the one who directed Jaws?", "Who is the wife of {value}?"),
    ("How heavy is the ferry that Ana Ruiz is the captain of?",
     "Which ferry is the one that Ana Ruiz is the captain of?", "How heavy is {value}?"),
])
def test_a_description_becomes_an_inner_question(question, inner, outer):
    assert decompose(question) == (inner, outer)


@pytest.mark.parametrize("text", ["How tall is the Eiffel Tower?", "add the milk that I like",
                                  "What did I do the same way that day?"])
def test_plain_requests_are_left_whole(text):
    assert decompose(text) is None


@pytest.mark.parametrize("question, inner, outer", [
    ("When was the captain of the Blue Heron born?", "What is the captain of the Blue Heron?", "When was {value} born?"),
    ("What is the home port of the ship of Ana Ruiz?", "What is the ship of Ana Ruiz?", "What is the home port of {value}?"),
    ("How heavy is Ana Ruiz's ship?", "What is the ship of Ana Ruiz?", "How heavy is {value}?"),
])
def test_a_description_hung_on_a_name(question, inner, outer):
    assert decompose(question) == (inner, outer)


@pytest.mark.parametrize("text", ["What is the capital of France?", "How tall is the Tower of London?",
                                  "What is Ana's ship?"])
def test_a_question_that_is_already_the_inner_one_stays(text):
    assert decompose(text) is None


def answers(table):
    def run(part, state):
        return B.Obs("done", table[part]) if part in table else B.Obs("missing", "nothing states it")
    return B.Move("docs", run)


QUESTION = "How tall is the tower that Gustave Eiffel built?"


def test_the_value_takes_the_place_of_the_description():
    move = answers({"Which tower is the one that Gustave Eiffel built?": "Gustave Eiffel built the Eiffel Tower.",
                    "How tall is the Eiffel Tower?": "The Eiffel Tower is 330 metres tall."})
    res = B.run(QUESTION, [move], value_of=lambda q, text: "the Eiffel Tower")
    assert res.status == "done"
    assert res.text == "Gustave Eiffel built the Eiffel Tower.\n\nThe Eiffel Tower is 330 metres tall."
    assert res.state.graph.can_finish() or res.state.graph.open_requests() == []


def test_without_a_value_the_first_miss_is_the_reply():
    res = B.run(QUESTION, [answers({})], value_of=lambda q, text: "")
    assert res.status == "missing" and res.text == "nothing states it"


@pytest.mark.parametrize("title", ["Alien (1979)", "Ocean's Eleven (2001)", "Kill Bill: Volume 1 (2003)"])
def test_a_description_hung_on_a_titled_work_is_its_own_question(title):
    assert decompose("In what year was the composer of the film %s born?" % title) == (
        "What is the composer of the film %s?" % title, "In what year was {value} born?")
