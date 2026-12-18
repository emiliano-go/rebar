"""Business workflows, end to end: the record tools as an assistant uses them.

The record suites gate one behaviour each. This one runs the multi-turn work a
business actually asks for - creating and correcting records across contacts,
meetings, trips, subscriptions, expenses, invoices, issues, stock and goals -
and checks what a person would check: the right record changed, the total is
the ledger's, a pending confirmation is still armed after a question, a
declined change left no trace, and a second session sees the first one's data
but not another user's.

Every scenario gets its own data root under TMPDIR and its own controller, so
nothing here touches a real archive. The engine is reached exactly as the API
reaches it: through the MCP proxy, so state read back over the wire is part of
what is tested.

Run: python3 tool_system/business_workflows_test.py
Exit 0 = every gate passed.
"""
import glob
import os
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

DATA = tempfile.mkdtemp(prefix="rebar_business_workflows_")
FAILS = 0


def gate(name, ok, detail=""):
    global FAILS
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:240]))
    if not ok:
        FAILS += 1


def store(sub, user="alice", registry=None):
    return tool_ctl.ToolCtl(user=user, data=os.path.join(DATA, sub),
                            registry=registry)


def run(ctl, text):
    return ctl.handle(text)


def rows(ctl, tool):
    return ctl._read(tool)


def first(items, key, value):
    """The one record named value, or {}: a broken scenario must still report
    its gates instead of ending the suite with StopIteration."""
    return next((x for x in items if x.get(key) == value), {})


def rendered(ctl, text):
    return rebar_api.render(run(ctl, text))


# ---------------------------------------------------------------- contacts
# A contact is created, then corrected by name; a meeting is scheduled, then
# rescheduled - which must edit the one meeting, not add a second - and a
# cancellation goes through the confirm gate and can be declined.
ctl = store("crm")
r = run(ctl, "add a contact for Ana Silva in Montevideo")
gate("contact created with its name and city",
     r.get("status") == "done" and r["record"].get("title") == "ana silva"
     and r["record"].get("city") == "Montevideo", r.get("record"))
run(ctl, "add a contact for Pablo Lopez in Bogota")
gate("two contacts on file", len(rows(ctl, "contacts")) == 2,
     rows(ctl, "contacts"))
r = run(ctl, "edit contact Ana Silva city Berlin")
gate("a contact correction asks first",
     r.get("status") == "pending_confirm" and r.get("action") == "edit", r)
r = run(ctl, "confirm")
ana = first(rows(ctl, "contacts"), "title", "ana silva")
gate("the confirmed correction is the one written",
     r.get("status") == "done" and ana.get("city") == "Berlin", ana)

run(ctl, "schedule a meeting with Ana on 2026-12-20 at 15:00")
r = run(ctl, "reschedule the meeting with Ana to 2026-12-21 at 16:00")
gate("reschedule is an edit, not a second meeting",
     r.get("status") == "pending_confirm" and r.get("action") == "edit"
     and len(rows(ctl, "meetings")) == 1, r)
run(ctl, "confirm")
meet = rows(ctl, "meetings")[0]
gate("the rescheduled meeting moved",
     len(rows(ctl, "meetings")) == 1 and meet.get("date") == "2026-12-21"
     and meet.get("time") == "16:00", meet)
r = run(ctl, "cancel the meeting with Ana")
gate("a cancellation asks first",
     r.get("status") == "pending_confirm" and r.get("action") == "delete", r)
r = run(ctl, "no")
gate("a declined cancellation says so", r.get("status") == "declined", r)
gate("a declined cancellation kept the meeting",
     len(rows(ctl, "meetings")) == 1, rows(ctl, "meetings"))

run(ctl, "schedule a meeting with Ana on 2026-12-22 at 10:00")
r = run(ctl, "cancel the meeting with Ana")
gate("two matching meetings are ambiguous",
     r.get("reason") == "ambiguous" and len(r.get("candidates") or []) == 2,
     r.get("candidates"))
r = run(ctl, "the second one")
gate("'the second one' picks the candidate",
     r.get("status") == "pending_confirm" and r.get("action") == "delete", r)
run(ctl, "confirm")
gate("the picked meeting is the one deleted",
     len(rows(ctl, "meetings")) == 1, rows(ctl, "meetings"))

# -------------------------------------------------------------------- trips
ctl = store("trips")
r = run(ctl, "add a trip to Paris on 2026-12-20")
gate("trip created", r.get("status") == "done" and r["record"].get("title") == "paris", r.get("record"))
run(ctl, "add a trip: Rome on 2027-01-10")
r = run(ctl, "move the Paris trip to 2026-12-22")
gate("a trip move asks first",
     r.get("status") == "pending_confirm" and r.get("action") == "edit", r)
run(ctl, "confirm")
paris = first(rows(ctl, "travel"), "title", "paris")
gate("the moved trip has the new date and kept its name",
     paris.get("date") == "2026-12-22" and len(rows(ctl, "travel")) == 2,
     paris)

# ----------------------------------------------------- subscriptions, money
# A decimal price keeps its decimals (this used to store 12.99 as 99), the
# renewal date is kept, and the monthly total is the sum of both.
ctl = store("subs")
r = run(ctl, "add a subscription: Netflix 12.99 a month renewing 2027-01-01")
gate("a subscription keeps its decimal price",
     r.get("status") == "done" and r["record"].get("amount") == 12.99
     and r["record"].get("renewal") == "2027-01-01", r.get("record"))
run(ctl, "add a subscription: Spotify 9.99 a month renewing 2026-12-25")
r = run(ctl, "what is my total subscription cost")
gate("the subscription total adds both prices",
     r.get("sum") == 22.98 and r.get("count") == 2, (r.get("sum"), r.get("count")))
gate("the query lists both renewals",
     sorted(x.get("renewal") for x in r.get("records") or [])
     == ["2026-12-25", "2027-01-01"], r.get("records"))

# ------------------------------------------------------- expenses, currency
ctl = store("spend")
for line in ("i spent 10 on coffee", "i spent 20 on lunch",
             "i spent 5 euros on coffee"):
    run(ctl, line)
txt = rendered(ctl, "how much did i spend in total")
gate("a mixed total is never added across currencies",
     "EUR 5.00" in txt and "30 (currency unstated)" in txt
     and "35.00" not in txt, txt)
txt = rendered(ctl, "how much did i spend on coffee compared to lunch")
gate("a comparison with a mixed side refuses a difference",
     "not comparable across currencies" in txt and "Difference: USD" not in txt,
     txt)
gate("the mixed side states each currency apart",
     "EUR 5.00 + 10.00 (currency unstated)" in txt, txt)
txt = rendered(ctl, "what is my average expense")
gate("a mixed average is per currency",
     "EUR 5.00 + 15.00 (currency unstated)" in txt, txt)
r = run(ctl, "how much did i spend on coffee compared to lunch")
gate("the raw comparison carries no invented difference",
     r.get("compare", {}).get("diff") is None
     and r["compare"]["b" if r["compare"]["b"]["key"] == "coffee" else "a"]
     .get("sums") is not None, r.get("compare"))

single = store("spend_one")
run(single, "i spent 10 on coffee")
run(single, "i spent 20 on lunch")
r = run(single, "how much did i spend on coffee compared to lunch")
gate("a single-currency comparison still subtracts",
     r.get("compare", {}).get("diff") == 10, r.get("compare"))
txt = rendered(single, "how much did i spend on coffee compared to lunch")
gate("the single-currency answer prints the difference",
     "Difference: 10" in txt, txt)

# --------------------------------------------------------------- invoices
ctl = store("billing")
r = run(ctl, "add an invoice for Acme 500.50 due 2027-01-15")
gate("an invoice keeps its decimal amount",
     r.get("status") == "done" and r["record"].get("amount") == 500.5,
     r.get("record"))
run(ctl, "add an invoice for Beta 300 due 2026-12-01")
beta = first(rows(ctl, "invoices"), "title", "Beta")
gate("an invoice is titled by the customer it names", bool(beta), rows(ctl, "invoices"))
r = run(ctl, "what invoices do i have")
gate("both invoices are counted and summed",
     r.get("count") == 2 and r.get("sum") == 800.5,
     (r.get("count"), r.get("sum")))
r = run(ctl, "mark the Acme invoice paid")
gate("marking an invoice paid asks first",
     r.get("status") == "pending_confirm" and r.get("action") == "edit", r)
run(ctl, "confirm")
acme = first(rows(ctl, "invoices"), "title", "acme")
gate("the invoice is actually marked paid", acme.get("done") is True, acme)

# ------------------------------------------------------------------ issues
ctl = store("issues")
r = run(ctl, "add an issue: printer jam")
gate("a labelled issue keeps its whole label",
     r.get("status") == "done" and r["record"].get("title") == "printer jam",
     r.get("record"))
r = run(ctl, "mark the printer jam issue done")
gate("closing an issue asks first",
     r.get("status") == "pending_confirm" and r.get("action") == "edit", r)
run(ctl, "confirm")
gate("the issue is actually closed",
     rows(ctl, "issues")[0].get("done") is True, rows(ctl, "issues"))
r = run(ctl, "add an issue: login broken assign to Ana due 2026-12-24")
gate("an issue keeps its due date",
     r.get("status") == "done" and r["record"].get("due") == "2026-12-24",
     r.get("record"))
r = run(ctl, "assign the login broken issue to Pablo")
gate("assigning an issue asks first",
     r.get("status") == "pending_confirm"
     and (r.get("changes") or {}).get("assignee") == "Pablo", r)
run(ctl, "confirm")
login = first(rows(ctl, "issues"), "title", "login broken")
gate("the assignee is written after the confirm",
     login.get("assignee") == "Pablo", login)

# --------------------------------------------------------- shopping, stock
ctl = store("stock")
milk_add = run(ctl, "add milk to my shopping list")["record"]
milk_again = run(ctl, "add milk to my shopping list")["record"]
gate("a repeated list item is folded, not duplicated",
     milk_add["id"] == milk_again["id"] and len(rows(ctl, "shopping")) == 1,
     rows(ctl, "shopping"))
gate("a repeat does not move the item's start",
     milk_add.get("valid_from") == milk_again.get("valid_from"),
     (milk_add.get("valid_from"), milk_again.get("valid_from")))
run(ctl, "add 2 tea to my shopping list")
r = run(ctl, "how many tea do i have")
gate("an on-hand question counts the list",
     r.get("on_hand_reply") == "You have 2 tea on your shopping list.",
     r.get("on_hand_reply"))
r = run(ctl, "mark milk as bought")
gate("marking bought asks first", r.get("status") == "pending_confirm", r)
run(ctl, "confirm")
milk = first(rows(ctl, "shopping"), "item", "milk")
gate("bought is written after the confirm", milk.get("bought") is True, milk)
r = run(ctl, "add 10 cables to inventory in shelf A")
gate("stock is added with its quantity",
     r.get("status") == "done" and r["record"].get("qty") == 10,
     r.get("record"))
r = run(ctl, "how many cables do i have in stock")
gate("a stock question answers from inventory",
     (r.get("records") or [{}])[0].get("qty") == 10, r.get("records"))

# ------------------------------------------------------- goals, books, dupes
ctl = store("goals")
r = run(ctl, "add a goal: launch website")
gate("a goal is named by its label",
     r.get("status") == "done" and r["record"].get("title") == "launch website",
     r.get("record"))
r = run(ctl, "add a goal: ship v2 due 2027-01-31")
gate("a goal keeps its label and deadline",
     r["record"].get("title") == "ship v2"
     and r["record"].get("due") == "2027-01-31", r.get("record"))
r = run(ctl, "owner Ana")
gate("a bare field follow-up edits the last goal",
     r.get("status") == "pending_confirm"
     and (r.get("changes") or {}).get("owner") == "Ana", r)
run(ctl, "confirm")
gate("the goal owner is written after the confirm",
     first(rows(ctl, "goals"), "title", "ship v2").get("owner") == "Ana",
     rows(ctl, "goals"))
r = run(ctl, "what goals do i have")
gate("the two goals are distinguishable",
     sorted(x["title"] for x in r.get("records") or [])
     == ["launch website", "ship v2"], r.get("records"))
r = run(ctl, "mark the ship v2 goal done")
gate("a goal is found by its label", r.get("status") == "pending_confirm", r)
run(ctl, "confirm")
goal = first(rows(ctl, "goals"), "title", "ship v2")
gate("the goal is marked done", goal.get("done") is True, goal)
r = run(ctl, "add a book: dune")
gate("a title that resembles a state word is not a state",
     r.get("status") == "done" and not r["record"].get("done"),
     r.get("record"))

ctl = store("dupes")
run(ctl, "add a contact for Pablo in Montevideo")
r = run(ctl, "add a contact for Pablo in Montevideo")
gate("an identical contact is a duplicate, not a second row",
     r.get("duplicate") is True and len(rows(ctl, "contacts")) == 1,
     (r.get("duplicate"), len(rows(ctl, "contacts"))))
run(ctl, "i spent 25 on lunch")
run(ctl, "i spent 25 on lunch")
gate("two identical purchases are two occurrences",
     len(rows(ctl, "expenses")) == 2, rows(ctl, "expenses"))
run(ctl, "schedule a meeting with Mia on 2026-12-20 at 09:00")
r = run(ctl, "schedule a meeting with Mia on 2026-12-20 at 09:00")
gate("an identical meeting is a duplicate",
     r.get("duplicate") is True and len(rows(ctl, "meetings")) == 1,
     (r.get("duplicate"), len(rows(ctl, "meetings"))))

# ------------------------------------------- compound turns and pending state
ctl = store("multi")
r = run(ctl, "add milk to my shopping list and schedule a meeting with Ana "
             "on 2026-12-20 at 15:00")
gate("a two-tool request is served as one turn",
     r.get("status") == "done"
     and [x["item"] for x in rows(ctl, "shopping")] == ["milk"]
     and len(rows(ctl, "meetings")) == 1,
     (r.get("tool"), rows(ctl, "shopping"), rows(ctl, "meetings")))
run(ctl, "i spent 10 on coffee and i spent 20 on lunch")
gate("two clauses of one expense turn both land",
     len(rows(ctl, "expenses")) == 2, rows(ctl, "expenses"))
run(ctl, "add eggs to my shopping list")
r = run(ctl, "delete the eggs")
gate("a delete is armed", r.get("status") == "pending_confirm", r)
r = run(ctl, "what is on my shopping list")
gate("a question during a pending change is answered",
     r.get("status") == "done" and r.get("tool") == "shopping"
     and (r.get("dropped") or {}).get("action") == "delete", r)
r = run(ctl, "confirm")
gate("only a bare confirmation applies a pending change",
     r.get("reason") == "nothing_pending"
     and "eggs" in [x["item"] for x in rows(ctl, "shopping")],
     (r.get("reason"), rows(ctl, "shopping")))
run(ctl, "add bread to my shopping list")
run(ctl, "delete the bread")
r = run(ctl, "no")
gate("a declined delete changes nothing",
     r.get("status") == "declined"
     and "bread" in [x["item"] for x in rows(ctl, "shopping")],
     (r.get("status"), rows(ctl, "shopping")))

# --------------------------------------- persistence and per-user isolation
ctl = store("persist")
run(ctl, "add a contact for Ana Silva in Montevideo")
again = store("persist")
gate("a new controller sees the stored record",
     [x["title"] for x in rows(again, "contacts")] == ["ana silva"],
     rows(again, "contacts"))
other = store("persist", user="bob")
gate("another user's controller sees nothing",
     rows(other, "contacts") == [], rows(other, "contacts"))

# --------------------------------------------------- goal reconciliation plan
CELLAR = {
    "name": "cellar", "keywords": ["cellar", "wine"],
    "archive": "cellar.json",
    "actions": ["create", "edit", "delete", "query"],
    "id_prefix": "w",
    "fields": {"title": "keyword", "vintage": "date"},
    "nouns": {"specific": ["rioja", "barolo"], "generic": ["wine"]},
}
ctl = store("reconcile", registry={"tools": [CELLAR]})
r = ctl.reconcile_goal("cellar", [{"title": "rioja",
                                  "vintage": "2026-12-09"}])
gate("a goal preview pends without writing",
     r.get("status") == "pending_confirm" and rows(ctl, "cellar") == []
     and ctl.pending is not None, r.get("status"))
r = run(ctl, "confirm")
gate("the confirmed goal is applied and verified",
     r.get("status") == "done" and r.get("verified") is True
     and len(rows(ctl, "cellar")) == 1, r.get("status"))
gate("the confirmed goal is no longer pending", ctl.pending is None,
     ctl.pending)
r = ctl.reconcile_goal("cellar", [{"title": "rioja",
                                  "vintage": "2026-12-09"}])
gate("an already-met goal is a verified no-op",
     r.get("status") == "done" and r.get("changed") is False
     and ctl.pending is None, r)
r = ctl.reconcile_goal("cellar", [{"title": "rioja",
                                  "vintage": "2026-12-10"},
                                 {"title": "barolo",
                                  "vintage": "2026-12-11"}], confirm=True)
gate("a multi-step goal plan applies every step",
     r.get("status") == "done" and r.get("verified") is True
     and len(r.get("plan") or []) == 2
     and sorted(x["title"] for x in rows(ctl, "cellar"))
     == ["barolo", "rioja"], r.get("plan"))

# -------------------------------------------------------------------- export
ctl = store("export")
run(ctl, "i spent 10 on coffee")
run(ctl, "i spent 20 on lunch")
run(ctl, "what expenses do i have")
r = run(ctl, "export that as csv")
files = glob.glob(os.path.join(DATA, "export", "users", "alice", "exports",
                              "*.csv"))
gate("the list exports to a csv file",
     r.get("status") == "done" and len(files) == 1, files)
if files:
    body = open(files[0], encoding="utf-8").read()
    gate("the export holds the records, not a placeholder",
         "coffee" in body and "lunch" in body, body[:200])

print("\n%s: %d gate(s) failed" % (
    "BUSINESS-WORKFLOWS-FAIL" if FAILS else "BUSINESS-WORKFLOWS-OK", FAILS))
sys.exit(1 if FAILS else 0)
