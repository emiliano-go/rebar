"""Time grammar: absolute and relative dates, times, ranges, recurrence, periods."""
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from organ.internal.timex import (Ambiguous, Period, answer_json, days_until, read_period,
                                  read_when, say_day, say_time)

TZ = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 12, 27, 10, 0, tzinfo=TZ)  # a Sunday


def test_relative_day_words_resolve_from_now():
    assert read_when("tomorrow at 3pm", NOW).day == date(2026, 12, 28)
    assert read_when("tomorrow at 3pm", NOW).start == time(15, 0)
    assert read_when("today", NOW).day == date(2026, 12, 27)
    assert read_when("the day after tomorrow", NOW).day == date(2026, 12, 29)


def test_in_n_hours_is_an_exact_instant_in_the_zone():
    reading = read_when("in 2 hours", NOW)
    assert reading.day == date(2026, 12, 27) and reading.start == time(12, 0)


def test_in_n_days_and_weeks_give_a_day_without_a_time():
    assert read_when("in 3 days", NOW).day == date(2026, 12, 30)
    reading = read_when("in two weeks", NOW)
    assert reading.day == date(2027, 1, 10) and reading.start is None


def test_day_of_month_without_year_is_the_next_occurrence_never_the_past():
    assert read_when("on the 3rd", NOW).day == date(2027, 1, 3)
    assert read_when("on the 27th", NOW).day == date(2026, 12, 27)  # today is still future
    assert read_when("march 3", NOW).day == date(2027, 3, 3)
    assert read_when("3 march at 9am", NOW).day == date(2027, 3, 3)


def test_explicit_year_is_used_as_written():
    assert read_when("March 3 2026", NOW).day == date(2026, 3, 3)
    assert read_when("2027-05-06", NOW).day == date(2027, 5, 6)


def test_weekday_words_resolve_on_or_after_today_and_next_is_strictly_after():
    assert read_when("friday", NOW).day == date(2027, 1, 1)  # 27 Dec 2026 is a Sunday
    assert read_when("next friday", NOW).day == date(2027, 1, 1)
    sunday = read_when("next sunday", NOW)
    assert sunday.day is None
    assert isinstance(sunday.problem, Ambiguous) and sunday.problem.reason == "same_weekday"


def test_clock_times_and_meridiem_rules():
    assert read_when("at 3pm", NOW).start == time(15, 0)
    assert read_when("at 14:30", NOW).start == time(14, 30)
    assert read_when("at 12am", NOW).start == time(0, 0)
    bare = read_when("at 9", NOW)
    assert bare.start is None and bare.problem.reason == "time_of_day"
    assert bare.problem.candidates == ("9am", "9pm") and bare.problem.token == "at 9"
    assert read_when("at 9:30", NOW).problem.candidates == ("9:30am", "9:30pm")


def test_time_only_means_its_next_occurrence():
    assert read_when("at 3pm", NOW).day == date(2026, 12, 27)  # 15:00 is still ahead
    assert read_when("at 9am", NOW).day == date(2026, 12, 28)  # 09:00 has passed today


def test_ranges_take_the_meridiem_of_their_end_when_that_keeps_order():
    reading = read_when("9-10am", NOW)
    assert (reading.start, reading.end) == (time(9, 0), time(10, 0))
    reading = read_when("4-5pm", NOW)
    assert (reading.start, reading.end) == (time(16, 0), time(17, 0))
    assert read_when("from 2pm to 3:30pm", NOW).end == time(15, 30)


def test_ambiguous_range_without_meridiem_asks_without_guessing():
    reading = read_when("9 to 10", NOW)
    assert reading.start is None and reading.problem.reason == "time_range"


def test_numeric_dates_are_day_first_only_when_unambiguous():
    assert read_when("20/12/2026", NOW).day == date(2026, 12, 20)
    assert read_when("12/20/2026", NOW).day == date(2026, 12, 20)
    slash = read_when("12/05 at 9pm", NOW)
    assert slash.problem.reason == "day_or_month_first"
    assert slash.problem.values == ("2027-05-12", "2027-12-05")


def test_every_weekday_repeats_weekly_from_its_first_day():
    reading = read_when("every monday at 9am", NOW)
    assert reading.repeat == "weekly:0" and reading.day == date(2026, 12, 28)


def test_daily_and_weekday_repeats_and_monthly():
    assert read_when("every day at 8am", NOW).repeat == "daily"
    assert read_when("every weekday at 7:15am", NOW).repeat == "weekdays"
    monthly = read_when("every month on the 1st at 9am", NOW)
    assert monthly.repeat == "monthly:1" and monthly.day == date(2027, 1, 1)


def test_unsupported_recurrence_is_a_problem_not_a_guess():
    assert read_when("every 2 hours", NOW).problem.reason == "unsupported_recurrence"


def test_day_stated_flag_distinguishes_a_default_from_words():
    assert read_when("at 4pm", NOW).day_stated is False
    assert read_when("tomorrow at 4pm", NOW).day_stated is True


def test_invalid_dates_are_flagged():
    assert read_when("february 30", NOW).problem.reason == "invalid_date"


def test_periods_for_questions():
    assert read_period("what do I have tomorrow?", NOW) == Period(
        date(2026, 12, 28), date(2026, 12, 28), "tomorrow")
    week = read_period("what is on this week", NOW)
    assert (week.start, week.end) == (date(2026, 12, 21), date(2026, 12, 27))
    nxt = read_period("anything next week", NOW)
    assert (nxt.start, nxt.end) == (date(2026, 12, 28), date(2027, 1, 3))
    assert read_period("what's coming up", NOW).end == date(2027, 1, 2)
    assert read_period("the next 5 days", NOW).end == date(2026, 12, 31)
    assert read_period("what do I have in march", NOW).start == date(2027, 3, 1)
    assert read_period("what do I have in december 2027", NOW).end == date(2027, 12, 31)
    assert read_period("what do I have", NOW) is None


def test_a_month_that_is_this_month_is_ambiguous_with_both_readings():
    reading = read_period("what do I have in december", NOW)
    assert isinstance(reading, Ambiguous) and reading.token == "in december"
    assert reading.values == ("December 2026", "December 2027")


def test_may_as_a_verb_is_not_a_month():
    assert read_period("what may I have", NOW) is None


def test_days_until_counts_calendar_days():
    assert days_until(date(2027, 1, 1), date(2026, 12, 27)) == 5
    assert days_until(date(2026, 12, 20), date(2026, 12, 27)) == -7


def test_say_helpers_are_short():
    assert say_day(date(2026, 12, 28), date(2026, 12, 27)) == "tomorrow"
    assert say_day(date(2027, 1, 3), date(2026, 12, 27)) == "Sun 3 Jan"
    assert say_time(time(9, 0)) == "9am" and say_time(time(21, 30)) == "9:30pm"


def test_answer_json_reads_a_question_card_answer():
    assert answer_json('{"answers":[{"id":"choice","selected":["9am"]}]}') == "9am"
    assert answer_json("tomorrow") is None


def test_naive_now_is_refused():
    with pytest.raises(ValueError):
        read_when("tomorrow", datetime(2026, 12, 27, 10, 0))
