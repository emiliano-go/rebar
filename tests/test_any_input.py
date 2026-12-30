"""Arithmetic and provenance checks hold for every input, not only the tidy ones."""
import itertools
import math

import pytest

from organ.consumer import answer_select
from organ.grounded import choose

ODD = [None, "bad", "", [], {}, float("nan"), float("inf"), -float("inf"), 10**400, True, "0.9", b"1", object()]


@pytest.mark.parametrize("source,name", [("state", "score"), ("rust", "confidence")])
@pytest.mark.parametrize("value", ODD, ids=repr)
def test_any_stated_figure_gets_a_verdict(source, name, value):
    from types import SimpleNamespace
    got = answer_select.reliable(SimpleNamespace(source=source, detail={name: value}))
    assert isinstance(got, bool)
    if value in ("bad", "") or isinstance(value, (list, dict)):
        assert got is False


def test_probability_is_one_for_every_finite_sum_and_never_falls():
    sums = [-1e308, -1e4, -750, -1, 0, 1, 750, 1e4, 1e308]
    said = [choose.probability([1.0], [x]) for x in sums]
    assert said == sorted(said) and all(0 <= x <= 1 for x in said)
    assert math.isclose(choose.probability([1.0], [1.0]), 1 / (1 + math.exp(-1)))


@pytest.mark.parametrize("some,keep", itertools.product([[], [""], ["", ""], ["", "kite"], ["...", "  ", "a kite"]], [0, 1, 2]))
def test_shortlist_keeps_what_it_is_asked_to(some, keep):
    got = choose.shortlist("where is the kite", some, keep)
    assert len(got) == min(keep, len(some)) and set(got) <= set(range(len(some)))
