"""Tests for organ.internal.mentions.scan."""

from __future__ import annotations

import pytest

from organ.internal.mentions import KINDS, Mention, scan

SENTENCES = [
    "The total is $1,234.50 and 25% of it went to tax.",
    "Meet on 3 March 2026 at 2:30 pm, or March 4, 2026 at 09:15.",
    "Email ops@example.com or see https://example.com/docs/a.html.",
    "Open /etc/hosts and ./src/main.py, then read report.pdf.",
    'He said "hello there" and `ls -la` and \'quoted\' text; don\'t split.',
    "Ticket AB-1234 and item x9 are open; temp was -12.5 degrees.",
    "Pay €20 or 15 GBP, or USD 7 to the fund; rate ¥300.",
    "Invalid 2026-02-30 and 3 February 2026 is fine; 1,000,000 units.",
    "Time 10am and 23:59 and 12:00 am.",
    "Between 1 and 2 items, 3/4 of the total, version 2.0 released.",
    "2026-03-04 and 2026-03-04T10:00 are both ISO.",
    "",
    "No mentions here at all.",
]


def _kinds(text: str) -> list[str]:
    return [m.kind for m in scan(text)]


def _by_kind(text: str, kind: str) -> list[Mention]:
    return [m for m in scan(text) if m.kind == kind]


def assert_offsets(text: str, mentions: list[Mention]) -> None:
    """Every mention slices back to its own text, and spans are sorted and disjoint."""
    previous_end = 0
    for m in mentions:
        assert m.text == text[m.start:m.end], m
        assert 0 <= m.start < m.end <= len(text), m
        assert m.start >= previous_end, f"overlap or unsorted at {m}"
        assert m.kind in KINDS, m
        previous_end = m.end


@pytest.mark.parametrize("sentence", SENTENCES)
def test_offset_invariant_over_every_sentence(sentence: str) -> None:
    assert_offsets(sentence, scan(sentence))


def test_mention_is_frozen() -> None:
    m = scan("42")[0]
    with pytest.raises(AttributeError):
        m.kind = "date"  # type: ignore[misc]


def test_empty_and_plain_text_have_no_mentions() -> None:
    assert scan("") == []
    assert scan("No mentions here at all.") == []


def test_results_are_sorted_by_start() -> None:
    starts = [m.start for m in scan(SENTENCES[0])]
    assert starts == sorted(starts)


# ---- numbers ----

def test_plain_integer() -> None:
    [m] = scan("count 42 items")
    assert (m.kind, m.text, m.value, m.start, m.end) == ("number", "42", 42, 6, 8)


def test_thousands_commas_and_decimal() -> None:
    mentions = scan("1,234,567 and 3.5")
    assert [(m.kind, m.value) for m in mentions] == [("number", 1234567), ("number", 3.5)]
    assert mentions[0].text == "1,234,567"


def test_negative_number() -> None:
    [m] = scan("temp was -12.5 degrees")
    assert (m.kind, m.text, m.value) == ("number", "-12.5", -12.5)


def test_hyphen_inside_word_is_not_a_sign() -> None:
    # "x-5" mixes letters and digits, so it is one id; the 5 is not a -5 number.
    assert [(m.kind, m.text) for m in scan("x-5")] == [("id", "x-5")]


def test_percent_is_its_own_kind() -> None:
    [m] = scan("25% of it")
    assert (m.kind, m.text, m.value) == ("percent", "25%", 25)
    [m] = scan("12.5%")
    assert (m.kind, m.value) == ("percent", 12.5)


def test_number_list_with_commas_is_not_thousands() -> None:
    assert [m.value for m in scan("1,2,3")] == [1, 2, 3]


def test_number_not_taken_from_inside_id() -> None:
    assert _kinds("ticket AB-1234 open") == ["id"]


# ---- money ----

def test_money_symbols() -> None:
    cases = {
        "$1,234.50": {"value": 1234.5, "unit": "USD"},
        "€20": {"value": 20, "unit": "EUR"},
        "£3": {"value": 3, "unit": "GBP"},
        "¥300": {"value": 300, "unit": "JPY"},
    }
    for text, expected in cases.items():
        [m] = scan(f"cost {text} now")
        assert (m.kind, m.text, m.value) == ("money", text, expected)


def test_money_codes_before_and_after() -> None:
    [after] = scan("15 GBP due")
    assert (after.kind, after.text, after.value) == ("money", "15 GBP", {"value": 15,
                                                                         "unit": "GBP"})
    [before] = scan("USD 7 total")
    assert (before.kind, before.text, before.value) == ("money", "USD 7", {"value": 7,
                                                                          "unit": "USD"})


def test_money_wins_over_inner_number() -> None:
    assert _kinds("pay $5 now") == ["money"]


def test_unknown_currency_code_is_not_money() -> None:
    assert "money" not in _kinds("CHF 5 and 5 CHF")


# ---- dates ----

def test_iso_date_value() -> None:
    [m] = scan("due 2026-03-04 sharp")
    assert (m.kind, m.text, m.value) == ("date", "2026-03-04", "2026-03-04")


def test_day_month_year_date() -> None:
    [m] = scan("on 3 March 2026 we")
    assert (m.kind, m.value) == ("date", "2026-03-03")


def test_month_day_year_date_with_and_without_comma() -> None:
    [m] = scan("on March 4, 2026 we")
    assert (m.text, m.value) == ("March 4, 2026", "2026-03-04")
    [m] = scan("on Sept 9 2026 we")
    assert (m.text, m.value) == ("Sept 9 2026", "2026-09-09")


def test_abbreviated_month_day_first() -> None:
    [m] = scan("on 5 Dec 2026")
    assert m.value == "2026-12-05"


def test_invalid_calendar_dates_are_not_dates() -> None:
    assert "date" not in _kinds("2026-02-30")
    assert "date" not in _kinds("31 February 2026")
    assert "date" not in _kinds("March 32, 2026")


def test_date_is_not_split_into_numbers() -> None:
    assert _kinds("2026-03-04") == ["date"]
    assert _kinds("3 March 2026") == ["date"]


def test_iso_datetime_keeps_date_and_time() -> None:
    mentions = scan("2026-03-04T10:00")
    assert [(m.kind, m.text) for m in mentions] == [("date", "2026-03-04"), ("time", "10:00")]


# ---- times ----

def test_24_hour_time() -> None:
    [m] = scan("at 23:59 tonight")
    assert (m.kind, m.value) == ("time", "23:59")


def test_24_hour_time_is_zero_padded() -> None:
    [m] = scan("at 09:15 sharp")
    assert m.value == "09:15"


def test_twelve_hour_times() -> None:
    assert _by_kind("at 2:30 pm", "time")[0].value == "14:30"
    assert _by_kind("at 10am", "time")[0].value == "10:00"
    assert _by_kind("at 12:00 am", "time")[0].value == "00:00"
    assert _by_kind("at 12 pm", "time")[0].value == "12:00"
    assert _by_kind("at 9 a.m. sharp", "time")[0].value == "09:00"


def test_invalid_twelve_hour_is_not_time() -> None:
    assert "time" not in _kinds("at 13pm")
    assert "time" not in _kinds("at 0am")


def test_ratio_is_not_time() -> None:
    assert "time" not in _kinds("ratio 3:2 here")


# ---- email, url, path ----

def test_email() -> None:
    [m] = scan("write ops@example.com today")
    assert (m.kind, m.text, m.value) == ("email", "ops@example.com", "ops@example.com")


def test_email_trailing_period_excluded() -> None:
    [m] = scan("mail a.b+c@mail.example.org.")
    assert m.text == "a.b+c@mail.example.org"


def test_url_strips_trailing_punctuation() -> None:
    [m] = scan("see https://example.com/docs/a.html.")
    assert (m.kind, m.text) == ("url", "https://example.com/docs/a.html")


def test_url_wins_over_inner_file_name_and_email() -> None:
    assert _kinds("https://user@example.com/a.txt") == ["url"]


def test_www_url() -> None:
    [m] = scan("go to www.example.com/page now")
    assert (m.kind, m.text) == ("url", "www.example.com/page")


def test_absolute_path() -> None:
    [m] = scan("open /etc/hosts now")
    assert (m.kind, m.text, m.value) == ("path", "/etc/hosts", "/etc/hosts")


def test_dot_relative_path_and_trailing_period() -> None:
    [m] = scan("edit ./src/main.py.")
    assert (m.kind, m.text) == ("path", "./src/main.py")


def test_home_path() -> None:
    [m] = scan("in ~/notes/todo.md today")
    assert (m.kind, m.text) == ("path", "~/notes/todo.md")


def test_bare_file_name_with_extension() -> None:
    [m] = scan("read report.pdf, then stop")
    assert (m.kind, m.text) == ("path", "report.pdf")


def test_relative_path_needs_extension() -> None:
    assert "path" not in _kinds("either and/or here")
    assert "path" not in _kinds("ratio 3/4 here")


def test_abbreviation_is_not_file_name() -> None:
    assert "path" not in _kinds("e.g. this and i.e. that")


def test_version_number_is_not_path() -> None:
    assert _kinds("version 2.0 released") == ["number"]


# ---- quoted ----

def test_double_quoted_value_is_inner_text() -> None:
    [m] = scan('he said "hello there" then')
    assert (m.kind, m.text, m.value) == ("quoted", '"hello there"', "hello there")


def test_backtick_quoted() -> None:
    [m] = scan("run `ls -la` now")
    assert (m.kind, m.value) == ("quoted", "ls -la")


def test_single_quoted() -> None:
    [m] = scan("a 'quoted' word")
    assert (m.kind, m.text, m.value) == ("quoted", "'quoted'", "quoted")


def test_apostrophes_inside_words_are_not_quotes() -> None:
    assert _kinds("don't split cat's toys") == []


def test_apostrophe_inside_word_does_not_close_quote() -> None:
    # The apostrophe in don't cannot close the quote opened before it.
    assert _kinds("say 'don't' now") == []


def test_quoted_span_swallows_inner_mentions() -> None:
    assert _kinds('"2026-03-04" was it') == ["quoted"]


# ---- ids ----

def test_id_mixing_letters_and_digits() -> None:
    [m] = scan("ticket AB-1234 open")
    assert (m.kind, m.text, m.value) == ("id", "AB-1234", "AB-1234")


def test_id_short_token() -> None:
    assert _by_kind("item x9 is", "id")[0].text == "x9"


def test_pure_letters_or_digits_are_not_ids() -> None:
    assert _kinds("hello world 12-34") == ["number", "number"]


# ---- overlap and precedence ----

@pytest.mark.parametrize(("text", "expected"), [
    ("at 10am sharp", ["time"]),
    ("file2024.log here", ["path"]),
    ("AB-1234.txt here", ["path"]),
    ("USD 7 today", ["money"]),
    ("3 March 2026 today", ["date"]),
])
def test_longer_specific_match_wins(text: str, expected: list[str]) -> None:
    assert _kinds(text) == expected


def test_mixed_sentence_kinds_in_order() -> None:
    text = "Meet on 3 March 2026 at 2:30 pm, cost $5, ticket AB-1234."
    assert _kinds(text) == ["date", "time", "money", "id"]
    assert_offsets(text, scan(text))


def test_spans_never_overlap_on_dense_text() -> None:
    text = " ".join(SENTENCES)
    assert_offsets(text, scan(text))


def test_ordinals_are_not_ids():
    assert all(m.kind != "id" for m in scan("the 3rd and 21st rows"))
    assert [m.kind for m in scan("ticket AB-12")] == ["id"]


def test_european_thousands_and_decimal_comma_is_one_amount() -> None:
    money = _by_kind("I paid €1.234,56 today", "money")
    assert [(m.text, m.value) for m in money] == [("€1.234,56", {"value": 1234.56, "unit": "EUR"})]
    assert [m.value for m in _by_kind("cost 1.234,56 USD", "money")] == [
        {"value": 1234.56, "unit": "USD"}]


def test_plain_dotted_number_keeps_its_english_reading() -> None:
    assert [m.value for m in _by_kind("version 1.234 ships", "number")] == [1.234]
