import datetime
from decimal import Decimal

from organ.graph import plan, reason_route
from organ.internal import record_query, steps
from organ.internal.fact_recall import Statement

TODAY = datetime.date(2026, 12, 27)
INVOICES = [{"title": "acme", "amount": 300, "due": "2026-11-01"},
            {"title": "bob", "amount": 100, "due": "2027-03-01"}]


def rows(archive):
    return INVOICES if archive == "invoices" else []


WORLD = steps.World(rows=rows, today=TODAY)


def test_a_phrase_about_the_records_becomes_a_figure():
    assert record_query.number("my average invoice", rows, TODAY).value == Decimal("200.00")
    assert record_query.number("what Acme owes", rows, TODAY).value == 300
    assert record_query.number("overdue invoices over 200", rows, TODAY).value == 300
    assert record_query.number("my favourite invoice", rows, TODAY) is None


def test_a_slot_can_be_a_record_figure_and_a_stated_number():
    ran = steps.run("add_tax", {"net": "my average invoice", "rate": "21%"}, WORLD,
                    "what's 21% VAT on my average invoice?")
    assert ran.value == 242


def test_a_number_left_over_means_the_question_was_not_understood():
    assert steps.run("percent_of", {"rate": "5%", "base": "200"}, WORLD, "5% of 200 and 30") is None


def test_the_head_is_checked_and_a_bad_pick_falls_to_the_next():
    def head(text):
        return [("add", 0.6, {"a": "80", "b": "nothing here"}),
                ("percent_of", 0.4, {"rate": "15 percent", "base": "80"})]
    ran, picked = reason_route.answer("the waiter deserves 15 percent and dinner came to 80, how big is the tip?",
                                      [], rows, TODAY, head)
    assert picked[0] == "percent_of" and ran.value == 12


def test_the_head_never_answers_a_request_to_write():
    def head(text):
        raise AssertionError("not asked")
    assert reason_route.answer("add 30 euros of coffee to my expenses", [], rows, TODAY, head) \
        == (None, None)


def test_a_later_step_uses_the_earlier_figure_or_nothing_is_answered():
    ran, nodes = plan.answer("what is my average invoice, and then what is 21% of that", [], rows,
                             TODAY)
    assert [n.needs for n in nodes] == [None, 0] and ran.value == 42
    assert plan.answer("what is my average invoice, then delete it", [], rows, TODAY) == (None, [])


def test_saved_facts_fill_a_think_step():
    said = [Statement("s1", "My brother Leo was born on 4 March 1990."),
            Statement("s2", "My sister Ines was born on 12 July 1995.")]
    ran = steps.run("older", {"a": "Leo", "b": "Ines"}, steps.World(statements=said, today=TODAY))
    assert ran.status == "done" and "Leo" in ran.text


def test_the_planner_looks_up_a_missing_value_before_giving_up():
    from organ.graph import loop_planner as lp
    assert lp._reads("get_order") and lp._reads("ls")
    assert not lp._reads("send_message") and not lp._reads("rm")


def test_a_head_pick_that_contradicts_the_operator_words_is_refused():
    # "to the power of" names no plain operation: the head's add is refused, not answered
    assert steps.run("add", {"a": "2", "b": "10"}, WORLD, "What is 2 to the power of 10?") is None


def test_the_same_number_can_fill_both_sides_when_the_question_states_it_twice():
    ran = steps.run("multiply", {"a": "12", "b": "12"}, WORLD, "Multiply 12 by 12 please.")
    assert ran.status == "done" and "144" in ran.text


def test_the_named_operation_runs_on_two_numbers_when_the_head_pick_does_not_fit():
    ran, picked = reason_route.answer("what's 12 by 12", [], rows, TODAY,
                                      lambda text: [("divide", 0.6, {"a": "12", "b": "12"})])
    assert ran.status == "done" and "144" in ran.text and picked[0] == "multiply"
