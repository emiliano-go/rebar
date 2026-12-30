import pytest

from organ.internal.math_organ import solve


@pytest.mark.parametrize("question, expected", [
    ("what is 20% of 1450?", "is 290."),
    ("add 21% VAT to 1200", "1,452 with tax"),
    ("remove 21% VAT from 1452", "1,200 before tax"),
    ("apply a 15% discount to 260", "221 after 15% off"),
    ("what was the original price if 221 is after a 15% discount?", "260 before"),
    ("what is the margin if I buy at 40 and sell at 65?", "Profit 25. Margin 38.46%"),
    ("what price gives a 30% margin on a cost of 70?", "Sell at 100"),
    ("what is the percentage change from 800 to 1000?", "Up 25%"),
    ("break even with fixed costs 5000, price 25 and unit cost 15", "500 units, 12,500"),
    ("monthly payment on a 10000 loan at 6% over 3 years", "304.22 a month"),
    ("monthly payment on a $250000 mortgage at 5% over 30 years", "$1,342.05 a month"),
    ("compound interest on 1000 at 5% for 10 years", "1,628.89"),
    ("5% commission on 12,000", "is 600."),
])
def test_business_sums(question, expected):
    got = solve(question)
    assert got is not None and expected in got.text, got and got.text
    assert got.status == "done"


def test_the_working_is_shown_and_a_follow_up_reuses_it():
    first = solve("what is the margin if I buy at 40 and sell at 65?")
    assert "(65 - 40) / 65 * 100 = 38.46%" in first.text
    again = solve("what markup is that?", first.problem)
    assert "markup 62.50%" in again.text


@pytest.mark.parametrize("text", [
    "add milk to my shopping list", "create an invoice for Acme 1200 due 2026-11-30",
    "what is the total of my expenses?", "I got 20% off the shoes I bought on 3 May for 50",
    "how much margin does the document set?", "remind me to pay the tax on 5 April",
])
def test_other_messages_are_left_alone(text):
    assert solve(text) is None


def test_a_missing_quantity_is_named():
    assert "fixed costs" in solve("when do I break even if I sell at 25?").text


@pytest.mark.parametrize("text", [
    "create an invoice for Acme 1200 plus 21% VAT",
    "remind me in 2 days to give Ana a 10% discount",
    "add an expense of 100 plus 21% tax",
])
def test_a_request_to_save_something_is_not_answered_as_a_sum(text):
    assert solve(text) is None


# -- power, follow-ups and units (deterministic organelles) -----------------------------
def test_powers_are_worked_from_their_words():
    assert solve("What is 2 to the power of 10?").text.startswith("2 to the power of 10 is 1,024")
    assert solve("2^10").text.startswith("2 to the power of 10 is 1,024")
    assert solve("raise 2 to the 10th power").text.startswith("2 to the power of 10 is 1,024")
    assert solve("10 squared").text.startswith("10 to the power of 2 is 100")


def test_a_follow_up_percent_reuses_the_base_of_the_last_problem():
    last = solve("What is 15 percent of 240?").problem
    assert solve("And what about 20 percent?", last).text.startswith("20% of 240 is 48")
    assert solve("And what about 20 percent?") is None


def test_units_convert_by_table_and_refuse_different_measures():
    assert solve("How many kilometers is 26 miles?").text.startswith("26 mi is 41.8429 km")
    assert solve("Convert 100 degrees Fahrenheit to Celsius.").text.startswith(
        "100 Fahrenheit is 37.7778 Celsius")
    assert solve("212 F to C").text.startswith("212 Fahrenheit is 100 Celsius")
    assert solve("26 miles in km").status == "done"
    assert solve("How many ounces are in 2 cups?").text.startswith("2 cups is 16 fl oz")
    assert solve("How many pounds are in 2 cups?").status == "missing"  # weight and volume
    assert solve("I ran 5 km in 30 minutes") is None  # two numbers: not a conversion
