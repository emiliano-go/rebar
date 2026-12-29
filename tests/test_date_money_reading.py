"""A day number is not the start of a year, thousands stay whole, and composite days are two away."""


from organ import latent_context, visual_core
from organ.consumer import consumer_calendar, memory_answer, synthesis
from organ.consumer.episodic_extract import _mention_date
from organ.value_completion_parts import dates

REF = (2026, 6, 10)  # the (year, month, day) form these readers take


def test_a_year_is_not_read_as_a_day():
    assert "20 March" not in str(_mention_date("We met in March 2015.", REF))
    assert "20" not in str(synthesis.parse_date_text("in March 2015", REF))[5:]
    assert all(d.day != 20 for _, d, _ in memory_answer.parse_dates("It happened in March 2015.", REF))


def test_day_first_dates_keep_their_day():
    got = memory_answer.parse_dates("Due 19 May 2021.", REF)
    assert [(d.month, d.day) for _, d, _ in got] == [(5, 19)]
    assert latent_context._REL_MONTH_DAY_RE.search("19 May 2021") is None


def test_thousands_stay_whole():
    assert visual_core._CURRENCY_RE.search("Total $1,234.50").group(0) == "$1,234.50"
    assert visual_core._AMOUNT_LINE_RE.search("Total $1,234.50").group(1) == "1,234.50"
    assert visual_core._CURRENCY_RE.search("EUR 12,50").group(0) == "EUR 12,50"   # decimal comma


def test_day_after_tomorrow_is_two_days_on():
    found = consumer_calendar.mentions("call me the day after tomorrow", REF)
    assert [f["date"] for f in found] == [(2026, 6, 12)]
