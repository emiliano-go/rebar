"""Calendar sums, rounding and ounces: the answer is worked out in code or not given."""
from datetime import datetime, timezone

import pytest

from organ.internal import date_math, math_organ, units

NOW = datetime(2026, 5, 6, 10, tzinfo=timezone.utc)      # a Wednesday


@pytest.mark.parametrize("text, said", [
    ("what is 2 weeks after 20 may", "Wednesday 3 June 2026"),
    ("what date is a month before march 31, 2027", "Sunday 28 February 2027"),
    ("how many days until halloween", "178 days"),
    ("how many weeks until 1 june", "3 weeks and 5 days"),
    ("how long until friday", "2 days"),
    ("how many days between 2026-05-01 and 2026-05-31", "30 days"),
])
def test_calendar(text, said):
    assert date_math.solve(text, NOW)[0] == said


@pytest.mark.parametrize("text", [
    "how many days did i work before friday", "what did i spend 2 days after 4 may",
    "how many days until my trip", "how many parcels came on friday", "what is on friday"])
def test_questions_about_records_are_left_alone(text):
    assert date_math.solve(text, NOW) is None


@pytest.mark.parametrize("text, said", [
    ("round 2.71828 to 3 decimal places", "2.718"), ("round 2.5", "3"), ("round 1,249 to the nearest hundred", "1,200"),
    ("round up 7.01", "8"), ("round 7.99 down", "7")])
def test_rounding(text, said):
    assert math_organ.solve(text).text.startswith(said)



def test_ounces_of_a_volume_are_fluid():
    assert units.convert("how many ounces in 2 cups")[0] == "done"
    assert units.convert("how many ounces in 2 miles")[0] == "missing"
