"""A stated figure can be checked by someone who does not trust the answer.

The claim is not that verification runs. It is that a stranger holding only what
the answer served can repeat the arithmetic and reach the same number, and that
changing any part of what it rests on is caught: the figure, a row, the count,
the named extreme, or one group of a breakdown.

The receipt comes from the organ's own builder and the check comes from
verify.py, which shares no arithmetic with the code that answered.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA = tempfile.mkdtemp(prefix="rebar_verify_")
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402
import verify  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)
for taught in ("i spent 25 dollars on lunch on monday",
               "i spent 12 dollars on coffee on friday",
               "i spent 40 dollars on taxi on monday"):
    assert ctl.handle(taught).get("status") == "done", taught


def ask(text):
    res = ctl.handle(text)
    return res, rebar_api._receipt(res)


# ---------- a total ----------
res, receipt = ask("how much did i spend in total")
gate("a total carries a receipt", receipt and receipt.get("shape") == "sum",
     receipt and receipt.get("shape"))
gate("the receipt names the field the total is over",
     receipt and receipt.get("field") == "amount",
     receipt and receipt.get("field"))
gate("the total agrees with its own rows", verify.verify(receipt)["ok"],
     verify.verify(receipt).get("detail"))

tampered = dict(receipt, claimed=float(receipt["claimed"]) + 1)
gate("a total that is off by one is caught", not verify.verify(tampered)["ok"],
     verify.verify(tampered).get("detail"))

rows = [dict(r) for r in receipt["rows"]]
rows[0] = dict(rows[0], amount=float(rows[0]["amount"]) + 5)
gate("a rewritten row is caught",
     not verify.verify(dict(receipt, rows=rows))["ok"],
     verify.verify(dict(receipt, rows=rows)).get("detail"))
gate("a dropped row is caught",
     not verify.verify(dict(receipt, rows=receipt["rows"][1:]))["ok"],
     verify.verify(dict(receipt, rows=receipt["rows"][1:])).get("detail"))

# ---------- a count ----------
res, receipt = ask("how many expenses do i have")
gate("a count carries a receipt", receipt and receipt.get("shape") == "count",
     receipt and receipt.get("shape"))
gate("the count agrees with its rows", verify.verify(receipt)["ok"],
     verify.verify(receipt).get("detail"))
gate("a count that does not match its rows is caught",
     not verify.verify(dict(receipt, claimed=int(receipt["claimed"]) + 1))["ok"],
     verify.verify(dict(receipt, claimed=int(receipt["claimed"]) + 1)).get("detail"))

# ---------- an extreme ----------
res, receipt = ask("what is my cheapest expense")
gate("an extreme carries a receipt", receipt and receipt.get("shape") == "min",
     receipt and receipt.get("shape"))
gate("the extreme agrees with its rows", verify.verify(receipt)["ok"],
     verify.verify(receipt).get("detail"))
gate("an extreme with the wrong figure is caught",
     not verify.verify(dict(receipt, claimed=float(receipt["claimed"]) + 1))["ok"],
     verify.verify(dict(receipt, claimed=float(receipt["claimed"]) + 1)).get("detail"))
gate("an extreme that names a record outside its rows is caught",
     not verify.verify(dict(receipt, record={"item": "invented",
                                             "amount": 0.01}))["ok"],
     verify.verify(dict(receipt, record={"item": "invented",
                                         "amount": 0.01})).get("detail"))

# ---------- a breakdown ----------
res, receipt = ask("how much did i spend by item")
gate("a breakdown carries a receipt", receipt and receipt.get("shape") == "group",
     receipt and receipt.get("shape"))
gate("the breakdown agrees with its rows", verify.verify(receipt)["ok"],
     verify.verify(receipt).get("detail"))
groups = [dict(g) for g in receipt["claimed"]]
groups[0] = dict(groups[0], sum=float(groups[0]["sum"]) + 3)
gate("a breakdown with one wrong group is caught",
     not verify.verify(dict(receipt, claimed=groups))["ok"],
     verify.verify(dict(receipt, claimed=groups)).get("detail"))

# ---------- claims it cannot check ----------
gate("an unknown shape is not verified",
     not verify.verify({"shape": "median", "rows": [{"amount": 1}],
                        "claimed": 1})["ok"])
gate("a figure with no rows is not verified",
     not verify.verify({"shape": "sum", "field": "amount",
                        "claimed": 77})["ok"])
gate("a sum on a field no row has is not verified",
     not verify.verify({"shape": "sum", "field": "nonsense",
                        "rows": [{"amount": 1}], "claimed": 1})["ok"])
gate("nothing at all is not verified", not verify.verify(None)["ok"])

# ---------- adversarial receipts ----------
rows = [{"id": 1, "amount": 10.0}, {"id": 2, "amount": 20.0}]
gate("a NaN claim is not accepted",
     not verify.verify({"shape": "sum", "field": "amount", "rows": rows,
                        "claimed": float("nan")})["ok"])
gate("a bool claim is not a number",
     not verify.verify({"shape": "count", "rows": [{"id": 1}],
                        "claimed": True})["ok"])
gate("a duplicated row is rejected rather than double counted",
     not verify.verify({"shape": "sum", "field": "amount",
                        "rows": rows + rows, "claimed": 60})["ok"])
gate("a group row with no money value is rejected",
     not verify.verify({"shape": "group", "groupBy": "kind",
                        "moneyField": "amount",
                        "rows": [{"kind": "a", "amount": 5}, {"kind": "a"}],
                        "claimed": [{"key": "a", "count": 2, "sum": 5}]})["ok"])
gate("a group stated twice is rejected",
     not verify.verify({"shape": "group", "groupBy": "kind",
                        "rows": [{"kind": "a", "x": 1},
                                 {"kind": "a", "x": 2}],
                        "claimed": [{"key": "a", "count": 2},
                                    {"key": "a", "count": 2}]})["ok"])

# ---------- a plain listing claims no figure ----------
res, receipt = ask("what expenses do i have")
gate("a listing carries no receipt", receipt is None, receipt and receipt.get("shape"))

print("VERIFY-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
