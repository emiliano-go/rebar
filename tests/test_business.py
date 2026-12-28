import datetime

from organ.internal import business

TODAY = datetime.date(2026, 12, 27)
DATA = {"invoices": [{"id": "v1", "title": "Acme", "amount": 1200, "due": "2026-11-30"},
                     {"id": "v2", "title": "Globex", "amount": 800, "due": "2027-01-15"},
                     {"id": "v3", "title": "Initech", "amount": 450, "due": "2026-12-01", "done": True}],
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
    assert [s[0] for s in plan.steps] == ["Acme 1,200"] and "1,200" in plan.intro


def test_a_quote_is_invoiced_once():
    assert ask("turn the Echo quote into an invoice").steps[0][2] == "invoices"
    assert "already has an invoice" in ask("turn the Globex quote into an invoice")


def test_a_step_that_would_write_elsewhere_is_declined():
    said = []

    def run(command):
        said.append(command)
        return {"status": "pending_confirm", "tool": "bash"} if len(said) == 1 else {
            "status": "declined"}

    plan = business.Plan("", [("x", "add x", "jobs", "")])
    assert "0 of 1" in business.carry_out(plan, run) and said == ["add x", "no"]


def test_other_messages_are_left_alone():
    for text in ("what is your profit margin?", "create an invoice for Acme 5",
                 "what is the average speed of a swallow?"):
        assert ask(text) is None, text


def test_one_customer_with_several_invoices_and_the_wrong_row_is_declined():
    rows = [{"id": "v1", "title": "Acme", "amount": 100, "due": "2026-11-01"},
            {"id": "v2", "title": "Acme", "amount": 200, "due": "2026-12-01"},
            {"id": "v3", "title": "Acme", "amount": 300, "due": "2027-03-01"}]
    plan = ask("mark all overdue invoices as paid", {"invoices": rows})
    assert [(s[1], s[3]) for s in plan.steps] == [
        ("mark the Acme invoice for 100 paid", "v1"), ("mark the Acme invoice for 200 paid", "v2")]
    said = []

    def run(command):
        said.append(command)
        if command.startswith("mark"):
            return {"status": "pending_confirm", "tool": "invoices", "record": {"id": "v3"}}
        return {"status": "done" if command == "yes" else "declined", "tool": "invoices"}

    assert "0 of 2" in business.carry_out(plan, run) and "yes" not in said


def test_a_yes_only_runs_right_after_its_question():
    import sys
    sys.path.insert(0, "tool_system")
    import api_graph_business as api

    class Ctl:
        ran = []

        def _read(self, tool):
            return DATA.get(tool, [])

        def handle(self, command):
            self.ran.append(command)
            return {"status": "done", "tool": "invoices"}

    ctl = Ctl()
    ask_pay = "mark all overdue invoices as paid"
    api.handle(ask_pay, "u", ctl)
    api.handle("what is 2% of 50?", "u", ctl)  # any other turn drops it
    assert api.handle("yes", "u", ctl) is None
    api.handle(ask_pay, "u", ctl)
    assert api.handle("yes", "u", ctl, said="Delete the contact? Say yes or no.") is None
    assert not ctl.ran
    intro = api.handle(ask_pay, "u", ctl)["text"]
    assert api.handle("yes", "u", ctl, said=intro)["status"] == "done" and ctl.ran


def test_tax_on_a_new_record_is_shown_before_saving():
    plan = ask("create an invoice for Zeta 1000 plus 21% VAT due 2027-02-01")
    assert plan.steps[0][1] == "create an invoice for Zeta 1210 due 2027-02-01"
    assert "1,210" in plan.intro
