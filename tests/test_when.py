from datetime import date

from organ.internal.looks import Found
from organ.internal.when import answer

TEXT = """## Session - 2023/03/01
I bought the bike today.
## Session - 2023/03/31
The car got new tyres.
"""


def reader(event, text, top=1):
    for line in text.splitlines():
        if any(w in line.lower() for w in ("bike", "car") if w in event.lower().split()):
            return [Found(line, text.index(line), 5.0)]
    return []


def test_which_came_first_and_last():
    assert answer("Which did I get first, the bike or the car?", TEXT, reader=reader).text == "the bike"
    assert answer("Which did I see to last, the bike or the car?", TEXT, reader=reader).text == "the car"


def test_gaps_are_counted_by_code():
    got = answer("How many days passed between the bike and the car?", TEXT, reader=reader)
    assert got.text == "30 days" and got.sources[0][1] == date(2023, 3, 1)
    got = answer("How many weeks ago did I buy the bike?", TEXT, date(2023, 3, 15), reader)
    assert got.text == "2 weeks"


def test_a_missing_thing_is_not_guessed():
    assert answer("Which did I get first, the bike or the boat?", TEXT, reader=reader) is None
    assert answer("What colour is the bike?", TEXT, reader=reader) is None
