"""Sentences that answer alike agree; different answers do not. The reader is the judge."""
import pytest

from organ.grounded.choose import same_answer

KENYA = "What is the capital of Kenya?"


@pytest.mark.parametrize("question, first, second, alike", [
    (KENYA, "The official capital of Kenya is Nairobi.",
     "After independence in 1963, Nairobi became the capital of the Republic of Kenya.", True),
    (KENYA, "The official capital of Kenya is Nairobi.", "The official capital of Kenya is Mombasa.", False),
    ("Who wrote Don Quixote?", "Don Quixote was written by Miguel de Cervantes, a Spanish novelist.",
     "Don Quixote is said to reflect the Spanish society in which Cervantes lived and wrote.", True),
    ("When did the Berlin Wall fall?", "The Berlin Wall fell on 9 November 1989.",
     "The wall came down in 1989.", True),
])
def test_same_answer(question, first, second, alike):
    assert same_answer(question, first, second) is alike
