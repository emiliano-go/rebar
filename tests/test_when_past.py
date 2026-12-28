from datetime import date

from organ.internal.carry import current
from organ.internal.when import happened

SAID = date(2023, 3, 15)  # a Wednesday


def test_a_date_inside_the_sentence_moves_the_event():
    assert happened("I met them yesterday", SAID) == date(2023, 3, 14)
    assert happened("that was two weeks ago", SAID) == date(2023, 3, 1)
    assert happened("I went last Saturday", SAID) == date(2023, 3, 11)
    assert happened("I flew on Valentine's Day", SAID) == date(2023, 2, 14)
    assert happened("the gala on December 3rd", SAID) == date(2022, 12, 3)
    assert happened("I watched the game", SAID) == SAID


def test_the_latest_sure_value_wins_unless_the_question_asks_for_before():
    spans = [(9.0, 10, "$350,000"), (8.0, 90, "$400,000"), (1.0, 200, "a house")]
    assert current("What am I pre-approved for?", spans) == "$400,000"
    assert current("What was my previous amount?", spans) == "$350,000"
