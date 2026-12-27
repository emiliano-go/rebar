import re

import pytest

from core_py.extraction_parts import number_binding

SOURCE = open(number_binding.__file__).read()


def stripped(text):
    """The date clean-up as the binder applies it."""
    start = SOURCE.index('r"\\b\\d{1,2}/\\d{1,2}/\\d{4}\\b"')
    end = SOURCE.index('"", self.stripped)', start)
    pattern = eval("(" + SOURCE[start:end].rstrip().rstrip(",") + ")")
    return re.sub(pattern, "", text)


@pytest.mark.parametrize("amount", ["1200", "2000", "2000.50", "1999", "450"])
def test_an_amount_beside_a_date_survives(amount):
    assert amount in stripped(f"invoice Acme {amount} due ")


@pytest.mark.parametrize("text", ["due March 5 2027", "bought in 2019", "1/2/2026"])
def test_a_year_of_a_date_still_goes(text):
    assert not re.search(r"\d{4}", stripped(text))
