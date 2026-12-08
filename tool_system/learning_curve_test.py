"""Does the assistant get better from being corrected, and by how much?

The review asks for learning that is continuous and measured, not learning that
is claimed. This measures it the way a person lives it: a question that goes to
the wrong tool, one correction sentence, then the same question again and a
reworded version of it. What is counted is which tool answers and what figure
it gives, because a right tool with a wrong number is not learning either.

Each lesson runs on its own store. Three lessons in one store answered each
other's questions in the first version of this file, and a measurement that
cannot separate its own cases reports a number about nothing.

Two things are held still on purpose. A control question that was already right
must score the same before and after, and a correction about milk must not
swallow a request to add milk to the shopping list. A word that was never
taught must not be captured by it either: soap stays untaught, and what it asks
stays what it is, which for "how much soap do i have" is a question about stock
that nothing here tracks. A lesson that spreads is not a lesson, it is damage.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.tool_ctl as tool_ctl  # noqa: E402

os.environ["REBAR_TOTEM"] = "0"
fails = 0

# rows whose item names belong to the shopping vocabulary, written straight to
# the expenses store: the person keeps a buy list and also buys the same things,
# so a price question can land on the list. What is measured is the price
# question, never an on-hand one: what the owner has in the cupboard is not a
# list row and not an expense, and no lesson may teach one as the other.
ROWS = (("milk", 6.5), ("eggs", 3.25), ("bread", 2.75))
CONTROL_ASK = "how much did i spend in total"
CONTROL_WANT = 12.5

LESSONS = (
    ("how much did i buy milk for", "milk", "how much milk", 6.5),
    ("how much did i buy eggs for", "eggs", "how much eggs", 3.25),
    ("how much did i buy bread for", "bread", "how much bread", 2.75),
)


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:180]))
    if not cond:
        fails += 1


def run_lesson(no, ask, subject, para, want):
    data = tempfile.mkdtemp(prefix="rebar_lesson%d_" % no)
    try:
        ctl = tool_ctl.ToolCtl(user="probe", data=data)
        for item, amount in ROWS:
            ctl.do_create("expenses", {"item": item, "amount": amount})
        control_before = ctl.handle(CONTROL_ASK)
        before = ctl.handle(para)
        ctl.handle(ask)              # the owner asks, the wrong tool answers
        cor = ctl.handle("no, that's the expenses tool")
        exact = ctl.handle(ask)
        after = ctl.handle(para)
        swallow = ctl.handle("add milk to the shopping list")
        soap = ctl.handle("how much soap do i have")
        control_after = ctl.handle(CONTROL_ASK)
        rows = []
        for root, _dirs, files in os.walk(data):
            for f in files:
                if f == "intent_corrections.json":
                    rows = json.load(open(os.path.join(root, f)))
        return {"ask": ask, "subject": subject, "para": para, "want": want,
                "before": before, "cor": cor, "exact": exact, "after": after,
                "swallow": swallow, "soap": soap, "rows": rows,
                "control": (control_before, control_after)}
    finally:
        shutil.rmtree(data, ignore_errors=True)


print("%-26s %-24s %-9s %-9s %-9s" % ("question", "reworded", "before",
                                      "corrected", "reworded"))
runs = []
for no, (ask, subject, para, want) in enumerate(LESSONS):
    r = run_lesson(no, ask, subject, para, want)
    runs.append(r)
    print("%-26s %-24s %-9s %-9s %-9s"
          % (ask, para,
             "%s/%s" % (r["before"].get("tool"), r["before"].get("sum")),
             "%s/%s" % (r["exact"].get("tool"), r["exact"].get("sum")),
             "%s/%s" % (r["after"].get("tool"), r["after"].get("sum"))))

gate("every lesson is a misroute before the correction",
     all(r["before"].get("tool") != "expenses" for r in runs),
     [r["before"].get("tool") for r in runs])
gate("the correction re-answers from the tool the owner named",
     all(r["cor"].get("tool") == "expenses" for r in runs),
     [r["cor"].get("tool") for r in runs])
gate("the corrected question is answered with the right figure",
     all(r["exact"].get("tool") == "expenses"
         and r["exact"].get("sum") == r["want"] for r in runs),
     [(r["exact"].get("tool"), r["exact"].get("sum")) for r in runs])
gate("a reworded question is answered right, which is the learning",
     all(r["after"].get("tool") == "expenses"
         and r["after"].get("sum") == r["want"] for r in runs),
     [(r["after"].get("tool"), r["after"].get("sum")) for r in runs])
gate("the reworded answer says it goes by a correction, not by a guess",
     all(r["after"].get("corrected_tool", {}).get("via") == "subject"
         and "going by your correction about" in (r["after"].get("note") or "")
         for r in runs),
     [(r["after"].get("corrected_tool"), r["after"].get("note")) for r in runs])
gate("a control question is answered the same before and after",
     all(r["control"][0].get("sum") == r["control"][1].get("sum") == CONTROL_WANT
         for r in runs),
     [(r["control"][0].get("sum"), r["control"][1].get("sum")) for r in runs])
gate("a request naming a taught word still belongs to its own tool",
     all(r["swallow"].get("tool") == "shopping" for r in runs),
     [r["swallow"].get("tool") for r in runs])
gate("an untaught word is not captured by the lesson, and its question stays "
     "what it is",
     all(r["soap"].get("reason") == "no_stock"
         and not r["soap"].get("corrected_tool") for r in runs),
     [(r["soap"].get("reason"), r["soap"].get("corrected_tool")) for r in runs])
gate("each lesson is one record naming the subject and the shape it taught",
     all(len(r["rows"]) == 1 and r["rows"][0].get("subject") == r["subject"]
         and r["rows"][0].get("shape") == "sum"
         and r["rows"][0].get("tool") == "expenses" for r in runs),
     [[(x.get("subject"), x.get("shape"), x.get("tool")) for x in r["rows"]]
      for r in runs])

print("\nlearning curve   before %d/%d   corrected %d/%d   reworded %d/%d"
      % (sum(r["before"].get("tool") == "expenses" for r in runs), len(runs),
         sum(r["exact"].get("tool") == "expenses" for r in runs), len(runs),
         sum(r["after"].get("tool") == "expenses" for r in runs), len(runs)))
print("LEARNING-CURVE-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
