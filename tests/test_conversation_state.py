"""A question that waits for a yes waits for one person in one chat."""
import itertools
import random
from collections import OrderedDict

import pytest

import conversation_state as talk


NAMES = ("asked", "offered", "found")


@pytest.mark.parametrize("seed", range(40))
def test_every_conversation_finds_only_what_it_left(seed):
    rng, held, away, was, left = random.Random(seed), {"records": 1}, OrderedDict(), None, {}
    who = list(itertools.product(("ann", "ben", "cy"), ("", "one", "two")))
    for n in range(120):
        now = rng.choice(who)
        talk.swap(held, NAMES, away, was, now)
        assert {k: held[k] for k in NAMES if k in held} == left.get(now, {}) and held["records"] == 1
        held[rng.choice(NAMES)] = n
        was, left[now] = now, {k: held[k] for k in NAMES if k in held}


def test_what_was_there_before_any_conversation_is_the_first_ones():
    held, away = {"asked": "kept"}, OrderedDict()
    talk.swap(held, NAMES, away, None, ("ann", ""))
    assert held == {"asked": "kept"}
    talk.swap(held, NAMES, away, ("ann", ""), ("ben", ""))
    assert held == {}
