import pytest

from organ.web_kind import can_answer


@pytest.mark.parametrize("question,sentence,held", [
    ("Who wrote Dubliners?", "Dubliners is a collection of stories by James Joyce.", True),
    ("Who wrote Dubliners?", "In 1956, Hugh Kenner wrote, \u201cDubliners is a book of epiphanies.\u201d", False),
    ("Who wrote Dubliners?", "Dubliners is a collection of fifteen short stories.", False),
    ("Who can apply for a visa?", "any adult with a valid passport may apply.", True),
    ("In what year was the bridge opened?", "The bridge opened to traffic in 1932.", True),
    ("In what year was the bridge opened?", "The bridge is famous for its arch.", False),
    ("How much does a ticket cost?", "Tickets are \u20ac18 for adults.", True),
    ("How much does a ticket cost?", "Tickets can be booked online.", False),
    ("How much water should an adult drink?", "Aim for about two litres a day.", True),
    ("What time does the library open?", "The library opens at 9 a.m. on weekdays.", True),
    ("What time does the library open?", "The library is open to everyone.", False),
    ("What does inflation mean?", "Inflation is a general rise in prices.", True),
])
def test_can_answer(question, sentence, held):
    assert can_answer(question, sentence) is held
