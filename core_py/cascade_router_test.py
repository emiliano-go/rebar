"""Gated D1 router prototype: decision-only unit tests.

Run with the venv python from the repo root:
    PYTHONPATH=core_py python core_py/cascade_router_test.py

No provider client, no handle, no network: route() is a pure function of the
observation dict.  Exit 0 iff every gate passes.
"""
import sys

sys.path.insert(0, "core_py")

import cascade_router as R  # noqa: E402

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-34s %s %s" % (name, "PASS" if cond else "FAIL", detail), flush=True)


def row(text, status="abstain", reason="no_tool", tool=None, **kw):
    r = {"text": text, "status": status, "reason": reason, "tool": tool,
         "action": None, "advice": False, "answer": "", "n_records": 0,
         "n_evidence": 0, "steps": 0, "personal_ask": False,
         "store_could_hold": False, "needs_archive": False}
    r.update(kw)
    return r


# -- structure -------------------------------------------------------------
d = R.route(row("who wrote dune"))
gate("returns (bool, list)", isinstance(d, tuple) and isinstance(d[0], bool)
     and isinstance(d[1], list), repr(d))
gate("unknown observation fails closed",
     R.route({"status": "abstain"}) == (True, ["router_error"]))

# -- world-knowledge writes are never executed -----------------------------
for text in ("mark the dune author as read",
             "log the director of dune in my movie list",
             "schedule a meeting with the creator of linux",
             "add the population of uruguay to my notes",
             "add a regex validator to my notes"):
    esc, flags = R.route(row(text, status="pending_confirm", tool="shopping"))
    gate("write guard: " + text[:26], esc and "world_knowledge_write" in flags,
         repr((esc, flags)))

# -- question-shaped world knowledge routed to a store ---------------------
for text in ("who wrote dune", "which author wrote dune",
             "who directed the dune movie", "who painted the mona lisa"):
    esc, flags = R.route(row(text, reason="nonexistent", tool="books",
                             store_could_hold=True))
    gate("question guard: " + text[:24],
         esc and "world_knowledge_question" in flags, repr((esc, flags)))

# -- legitimate owner-data turns stay local --------------------------------
for text in ("add yogurt to my shopping list", "what is on my shopping list",
             "add a meeting with Leo tomorrow at 3",
             "remember that my wifi password is hunter2",
             "add the book Dune to my reading list"):
    esc, flags = R.route(row(text, status="done", tool="shopping"))
    gate("personal lane: " + text[:26], not esc, repr((esc, flags)))

# -- pending_confirm without a write is not consent ------------------------
esc, flags = R.route(row("yes, use the second one", status="pending_confirm"))
gate("pending non-write escalates",
     esc and flags == ["pending_without_write"], repr((esc, flags)))

# -- documents gate --------------------------------------------------------
row_ans = row("when is the dentist appointment", status="done", tool="docs",
              needs_archive=True, n_evidence=2)
row_miss = row("what is the capital of australia", status="abstain",
               reason="no_tool", needs_archive=True)
gate("docs answered -> local", R.route(row_ans) == (False, []), repr(R.route(row_ans)))
gate("docs missing local -> local",
     R.route(row_miss, "local") == (False, ["doc_missing_local"]))
gate("docs missing escalate -> escalate",
     R.route(row_miss, "escalate") == (True, ["doc_missing_escalate"]))
gate("docs missing d1 -> falls through to gap rule",
     R.route(row_miss, "d1")[0] is True, repr(R.route(row_miss, "d1")))

# -- advice / gap+shape ----------------------------------------------------
gate("advice escalates", R.route(row("what is the warranty", advice=True))[0])
gate("gap+shape escalates",
     R.route(row("summarise the meeting notes in the archive",
                 reason="no_tool"))[0])
gate("plain smalltalk stays local",
     not R.route(row("hi", status="done", tool=None))[0])

# -- the 153 guard precision check is in the eval, not here ----------------
bad = [n for n, ok in GATES if not ok]
print("\n%d/%d gates passed" % (len(GATES) - len(bad), len(GATES)))
sys.exit(1 if bad else 0)
