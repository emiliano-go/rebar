"""The calendar behind organ.graph.when, against Python's own calendar: no sentence is read here."""
from datetime import date, timedelta

import pytest

from organ.graph.when import Days, When, resolve, shift, whole

TODAY = [date(2026, 12, 30), date(2028, 2, 29), date(2027, 1, 1), date(2027, 3, 31)]


@pytest.mark.parametrize("today", TODAY)
@pytest.mark.parametrize("n", [1, 5, 40])
def test_the_same_amount_said_five_ways(today, n):
    def said(shape, side="ahead"):
        return resolve(When(shape, side, "now", n, "day"), today)
    step = timedelta(days=n)
    assert said("once") == Days(today + step, today + step)
    assert said("once", "back") == Days(today - step, today - step)
    assert said("stretch") == Days(today, today + step - timedelta(days=1))
    assert said("stretch", "back") == Days(today - step, today)
    assert said("repeat").every == (n, "day")
    assert said("length") == Days()


@pytest.mark.parametrize("today", TODAY)
def test_a_weekday_lies_on_the_side_it_is_said_to(today):
    for weekday in range(7):
        ahead = resolve(When("once", "ahead", "itself", weekday=weekday), today).start
        back = resolve(When("once", "back", "itself", weekday=weekday), today).start
        assert ahead.weekday() == back.weekday() == weekday
        assert timedelta(0) <= ahead - today < timedelta(7)
        assert timedelta(0) < today - back <= timedelta(7)


@pytest.mark.parametrize("today", TODAY)
def test_a_date_without_a_year_is_the_nearest_on_its_side(today):
    for month in range(1, 13):
        for day in (1, 28, 29, 30, 31):
            for side in ("ahead", "back"):
                got = resolve(When("once", side, "itself", month=month, day=day), today).start
                if got is None:
                    assert (month, day) in {(2, 30), (2, 31), (4, 31), (6, 31), (9, 31), (11, 31)}
                else:
                    assert (got.month, got.day) == (month, day)
                    assert got >= today if side == "ahead" else got <= today


@pytest.mark.parametrize("today", TODAY)
def test_counting_from_a_named_day(today):
    named = resolve(When("once", "ahead", "itself", month=6, day=10), today).start
    for side, sign in (("ahead", 1), ("back", -1)):
        got = resolve(When("once", side, "stated", 2, "week", month=6, day=10), today).start
        assert got == named + sign * timedelta(days=14)


@pytest.mark.parametrize("today", TODAY)
def test_whole_weeks_and_months(today):
    for unit in ("week", "month", "year"):
        before, here, after = (resolve(When("stretch", s, "now", None, unit), today) for s in ("back", "here", "ahead"))
        assert here.start <= today <= here.end
        assert before.end + timedelta(days=1) == here.start and here.end + timedelta(days=1) == after.start
        assert (here.start, here.end) == whole(today, unit)


def test_the_last_day_of_a_shorter_month():
    assert shift(date(2027, 1, 31), 1, "month") == date(2027, 2, 28)
    assert shift(date(2028, 2, 29), 1, "year") == date(2029, 2, 28)
