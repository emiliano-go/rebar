"""What the loop may send outside, and what a follow-up means."""
from __future__ import annotations

import pytest

from organ.graph import context, scope


@pytest.mark.parametrize("text", [
    "how much did I spend on lunch?", "how much does Acme Foods owe us?", "what do I have on Friday?",
    "are we open on Mondays?", "when is my car due for service?", "how do I reset my router?",
    "did we ship the Harper order?",
])
def test_own_affairs_stay_in(text):
    assert scope.own(text)


@pytest.mark.parametrize("text", [
    "who wrote Don Quixote?", "how do I boil eggs?", "can I freeze bread?", "tell me who painted Guernica?",
    "what is the capital of the US?", "give me the height of Everest?",
])
def test_world_questions_may_leave(text):
    assert not scope.own(text)


def test_and_with_a_whole_question_is_resolved_to_the_person_answered():
    earlier = [("who wrote Don Quixote?", ["Miguel de Cervantes wrote Don Quixote."])]
    assert context.meanings("and when was he born?", earlier)[0] == "when was Miguel de Cervantes born?"


def test_and_with_a_new_subject_still_swaps_it():
    earlier = [("Who commands the Meridian Star?", ["Ana Ruiz commands it."])]
    assert context.meanings("and the Blue Heron?", earlier) == ["Who commands the Blue Heron?"]


def test_nobody_named_is_nobody_to_search_for():
    assert context.unnamed("and when was he born?")
    assert not context.unnamed("when was Ada Lovelace born and where did she live?")
