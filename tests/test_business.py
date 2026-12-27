import datetime

from organ.internal import business

TODAY = datetime.date(2026, 12, 27)
DATA = {"invoices": [{"title": "Acme", "amount": 1200, "due": "2026-11-30"},
                     {"title": "Globex", "amount": 800, "due": "2027-01-15"},
                     {"title": "Initech", "amount": 450, "due": "2026-12-01", "done": True}],
        "expenses": [{"item": "marketing", "amount": 300}, {"item": "travel", "amount": 120}],
        "quotes": [{"title": "Echo", "amount": 2000}, {"title": "Globex", "amount": 800}]}


def ask(text, data=DATA):
    return business.answer(text, lambda tool: data.get(tool, []), TODAY)


def test_reads_use_every_row():
    assert ask("average invoice amount").startswith("816.67")
    assert ask("who owes us the most?").startswith("Acme owes the most: 1,200")
    assert "2,030" in ask("what is my profit?")  # 2450 billed - 420
    assert "marketing: 300 (71%)" in ask("how much did I spend by category?")


def test_currencies_are_not_mixed():
    rows = [{"title": "A", "amount": 1, "currency": "EUR"}, {"title": "B", "amount": 2}]
    assert "different currencies" in ask("average invoice amount", {"invoices": rows})


def test_a_change_is_only_planned():
    plan = ask("mark all overdue invoices as paid")
    assert [s[0] for s in plan.steps] == ["Acme"] and "1,200" in plan.intro


def test_a_quote_is_invoiced_once():
    assert ask("turn the Echo quote into an invoice").steps[0][2] == "invoices"
    assert "already has an invoice" in ask("turn the Globex quote into an invoice")


def test_a_step_that_would_write_elsewhere_is_declined():
    said = []

    def run(command):
        said.append(command)
        return {"status": "pending_confirm", "tool": "bash"} if len(said) == 1 else {
            "status": "declined"}

    plan = business.Plan("", [("x", "add x", "jobs")])
    assert "0 of 1" in business.carry_out(plan, run) and said == ["add x", "no"]


def test_other_messages_are_left_alone():
    for text in ("what is your profit margin?", "create an invoice for Acme 5",
                 "what is the average speed of a swallow?"):
        assert ask(text) is None, text
