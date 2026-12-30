"""The gate's judge: writes must be exact, a decline is a fail where an answer is wanted."""
from scripts.gate import TODAY, judge, normal


def test_dates_and_amounts_read_one_way():
    assert normal("Tuesday 29 December 2026") == "tuesday 2026-12-29"
    assert normal("4.50 and Dec 29, 2026") == "4.5 and 2026-12-29"


def test_writes_are_exact_and_declines_fail():
    row = {"w": [["+", "expenses", ["coffee", "4.50", "{d0}"]]]}
    added = [("+", "expenses", {"item": "coffee", "amount": 4.5, "date": str(TODAY)})]
    assert judge(row, "Recorded.", added) == ""
    assert judge(row, "Recorded.", added * 2).startswith("write: unexpected")
    assert judge(row, "Recorded.", []).startswith("write: missing")
    assert judge({"a": ["paris"]}, "I'm not sure what you're asking, so nothing.", []) == "reply lacks paris"
    assert judge({}, "I'm not sure what you're asking, so nothing.", []) == "declined"
    assert judge({"k": "no"}, "I can't do that here.", []) == ""
