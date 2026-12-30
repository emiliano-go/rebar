"""A bill that states its total is not added up again."""
import pytest

from organ.visual_core import amount_of, printed_total

BILLS = [
    (["Latte USD 4.50", "Muffin USD 3.50", "Total USD 8.00"], "8.00"),
    (["Hammer $12.00", "Subtotal $12.00", "Tax $1.20", "TOTAL $13.20"], "13.20"),
    (["Rent $900.00", "Sub total $900.00", "Balance due $450.00", "Paid $450.00"], "450.00"),
    (["Soap $2.00", "Total $2.00", "Tip $1.00", "Grand total $3.00", "Thank you"], "3.00"),
]


@pytest.mark.parametrize("lines, total", BILLS)
def test_the_stated_total(lines, total):
    assert printed_total(lines)[0] == total


def test_no_total_stated():
    assert printed_total(["Latte $4.50", "Subtotal $4.50"]) is None
    assert amount_of("Thank you") is None
