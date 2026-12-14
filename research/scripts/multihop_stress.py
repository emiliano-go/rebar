"""Stress the multihop resolver past its current gates.

Each case seeds a fresh workspace, asks one hard question, and checks
the outcome (status / sales / entity / answer mentions). Categories:
deep chains, comparisons, time windows, cross-source joins, currency
formats, set aggregates, negation, fuzzy punctuation, long cycles,
decimals. Prints PASS/FAIL per case; exit 1 if any fail (by design
today: most should fail - this measures the ceiling).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tool_system"))
import torch  # noqa: F401
from multihop_test import fresh, ask, inv, sales_of

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print("%-40s %s %s" % (name, "ok" if ok else "FAIL",
                           "" if ok else str(detail)[:140]), flush=True)


def teach(ctl, *sentences):
    for s in sentences:
        ctl.handle(s)


def main():
    # 1. deep chain: 5 relations (provider parent owner controller group)
    _, ctl = fresh([inv(1, "FinalCo invoice", 42)])
    teach(ctl,
          "remember that Alpha's provider is Beta",
          "remember that Beta's parent is Gamma",
          "remember that Gamma's owner is Delta",
          "remember that Delta's controller is Epsilon",
          "remember that Epsilon's group is FinalCo")
    r = ask(ctl, "sales of Alpha's provider's parent's owner")
    check("3-hop chain", r.get("status") == "done"
          and (r.get("records") or [{}])[0].get("entity") == "Delta"
          and sales_of(r) == 0, r)
    r = ask(ctl, "sales of Alpha's provider's parent's owner"
                 "'s controller's group")
    check("5-hop chain", r.get("status") == "done" and sales_of(r) == 42, r)

    # 2. comparison
    _, ctl = fresh([inv(1, "Helios Group invoice", 70),
                    inv(2, "Selene invoice", 30)])
    teach(ctl, "remember that Solar's provider is Helios Group",
          "remember that Lunar's provider is Selene")
    r = ask(ctl, "which has more sales, Solar's provider or Lunar's provider")
    ans = str(r.get("answer") or "")
    check("compare providers",
          r.get("status") == "done" and "Helios" in ans
          and "70" in ans and "30" in ans, r)

    # 3. time window
    _, ctl = fresh([{"id": "i1", "title": "Helios Group invoice",
                     "amount": 70, "due": "2026-11-05", "done": True},
                    {"id": "i2", "title": "Helios Group invoice",
                     "amount": 30, "due": "2026-12-05", "done": True}])
    r = ask(ctl, "what are the sales of Helios Group in November")
    check("november window", r.get("status") == "done"
          and sales_of(r) == 70, r)
    r = ask(ctl, "what are the sales of Helios Group")
    check("all-time sales", sales_of(r) == 100, r)

    # 4. cross-source join: alias fuzzy, provider in sqlite, sales in csv
    import sqlite3
    root, ctl = fresh([])
    inbox = os.path.join(root, "users", "default", "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    open(os.path.join(inbox, "sales.csv"), "w").write(
        "company,revenue\nHelios Group,70\n")
    dbp = os.path.join(root, "ext.db")
    conn = sqlite3.connect(dbp)
    conn.execute("CREATE TABLE providers (company TEXT, provider TEXT)")
    conn.execute("INSERT INTO providers VALUES ('Solaris LTD',"
                 " 'Helios Group')")
    conn.commit(); conn.close()
    ctl.databases.connect(dbp, "ops")
    r = ask(ctl, "Give me the sales of Solar's provider")
    check("cross-source join", r.get("status") == "done"
          and sales_of(r) == 70, r)

    # 5. currency format in invoices
    _, ctl = fresh([{"id": "i1", "title": "Helios Group invoice",
                     "amount": "$1,200", "due": "2026-12-01",
                     "done": True}])
    r = ask(ctl, "what are the sales of Helios Group")
    check("dollar-string amount", sales_of(r) == 1200, r)

    # 6. set aggregate over two subjects (fuzzy aliases both)
    _, ctl = fresh([inv(1, "Solaris LTD invoice", 350),
                    inv(2, "Lunaria invoice", 30)])
    teach(ctl, "remember that Solar is Solaris LTD",
          "remember that Lunar is Lunaria")
    r = ask(ctl, "what are the total sales of Solar and Lunar")
    check("set aggregate", r.get("status") == "done"
          and sales_of(r) == 380, r)

    # 7. negation: excluding the actual provider must not answer it
    _, ctl = fresh([inv(1, "Helios Group invoice", 70)])
    teach(ctl, "remember that Solar's provider is Helios Group")
    r = ask(ctl, "sales of Solar's provider, not Helios Group")
    check("negated provider not answered",
          r.get("status") == "abstain", r)

    # 8. fuzzy punctuation
    _, ctl = fresh([inv(1, "Solaris LTD invoice", 350)])
    r = ask(ctl, "what are the sales of Solaris Ltd.")
    check("punctuation fuzzy", r.get("status") == "done"
          and sales_of(r) == 350, r)

    # 9. long cycle (3 providers looping)
    _, ctl = fresh([])
    teach(ctl, "remember that Alpha's provider is Beta",
          "remember that Beta's provider is Gamma",
          "remember that Gamma's provider is Alpha")
    r = ask(ctl, "sales of Alpha's provider's provider's provider")
    check("3-cycle abstains", r.get("status") == "abstain"
          and "cycles" in str(r.get("note", "")), r)

    # 10. decimal amounts sum exactly
    _, ctl = fresh([inv(1, "Helios Group invoice", "70.50"),
                    inv(2, "Helios Group invoice", "29.50")])
    r = ask(ctl, "what are the sales of Helios Group")
    check("decimal sum", sales_of(r) == 100, r)

    # 11. relative windows (seeded relative to today, robust to run date)
    import datetime as _dt
    _today = _dt.date.today()
    _lm = (_today.year - 1, 12) if _today.month == 1 \
        else (_today.year, _today.month - 1)
    _, ctl = fresh([
        {"id": "i1", "title": "Helios Group invoice", "amount": 70,
         "due": "%04d-%02d-05" % _lm, "done": True},
        {"id": "i2", "title": "Helios Group invoice", "amount": 30,
         "due": "%04d-%02d-05" % (_today.year, _today.month),
         "done": True}])
    teach(ctl, "remember that Solar's provider is Helios Group")
    r = ask(ctl, "what are the sales of Solar's provider last month")
    check("last month window", r.get("status") == "done"
          and sales_of(r) == 70, r)
    r = ask(ctl, "what are the sales of Solar's provider this year")
    check("this year window", sales_of(r) == 100, r)

    # 12. difference comparison
    _, ctl = fresh([inv(1, "Helios Group invoice", 70),
                    inv(2, "Selene invoice", 30)])
    teach(ctl, "remember that Solar's provider is Helios Group",
          "remember that Lunar's provider is Selene")
    r = ask(ctl, "how much more sales of Solar's provider "
                 "than Lunar's provider")
    ans = str(r.get("answer") or "")
    check("difference comparison", r.get("status") == "done"
          and "40" in ans and "Helios" in ans, r)

    # 13. temporal ranges: since / between / quarter (2026 records)
    _, ctl = fresh([
        {"id": "i1", "title": "Helios Group invoice", "amount": 10,
         "due": "2026-05-05", "done": True},
        {"id": "i2", "title": "Helios Group invoice", "amount": 20,
         "due": "2026-06-05", "done": True},
        {"id": "i3", "title": "Helios Group invoice", "amount": 30,
         "due": "2026-10-05", "done": True},
        {"id": "i4", "title": "Helios Group invoice", "amount": 40,
         "due": "2026-11-05", "done": True},
        {"id": "i5", "title": "Helios Group invoice", "amount": 50,
         "due": "2026-12-05", "done": True}])
    r = ask(ctl, "what are the sales of Helios Group since June 2026")
    check("since window", sales_of(r) == 140, r)
    r = ask(ctl, "what are the sales of Helios Group between June 2026 "
                 "and October 2026")
    check("between window", sales_of(r) == 50, r)
    r = ask(ctl, "what are the sales of Helios Group in Q4 2026")
    check("quarter window", sales_of(r) == 120, r)

    # 14. ratio comparison
    _, ctl = fresh([inv(1, "Helios Group invoice", 70),
                    inv(2, "Selene invoice", 30)])
    teach(ctl, "remember that Solar's provider is Helios Group",
          "remember that Lunar's provider is Selene")
    r = ask(ctl, "sales of Solar's provider as a percentage of "
                 "sales of Lunar's provider")
    ans = str(r.get("answer") or "")
    check("ratio comparison", r.get("status") == "done"
          and "233" in ans, r)

    print("stress: %d/%d ok" % (sum(RESULTS), len(RESULTS)), flush=True)
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
