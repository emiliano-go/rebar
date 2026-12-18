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
         "store_could_hold": False, "needs_archive": False,
         "source": "", "source_text": None}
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
              needs_archive=True, n_evidence=2, answer="10:00",
              source="delivery.md > dentist", source_text="Dentist 10:00")
row_miss = row("what is the capital of australia", status="abstain",
               reason="no_tool", needs_archive=True)
gate("docs answered -> local", R.route(row_ans) == (False, []), repr(R.route(row_ans)))
gate("docs missing local -> local",
     R.route(row_miss, "local") == (False, ["doc_missing_local"]))
gate("docs missing escalate -> escalate",
     R.route(row_miss, "escalate") == (True, ["doc_missing_escalate"]))
gate("docs missing d1 -> falls through to gap rule",
     R.route(row_miss, "d1")[0] is True, repr(R.route(row_miss, "d1")))

# -- document-answer evidence check ---------------------------------------
_uncited = row("what budget does plan v2 have", status="done", tool="docs",
               needs_archive=True, answer="300 dollars", source="")
_ungrounded = row("what budget does plan v2 have", status="done", tool="docs",
                  needs_archive=True, answer="300 dollars", source="plan.md",
                  source_text="Plan v2: budget 450 dollars, timeline 5 weeks.")
_grounded = row("what budget does plan v2 have", status="done", tool="docs",
                needs_archive=True, answer="450 dollars", source="plan.md",
                source_text="Plan v2: budget 450 dollars, timeline 5 weeks.")
_unknown = row("what is Q14", status="done", tool="docs", needs_archive=True,
               answer="unknown", source="glossary.md", source_text="Q14: none")
_conflict = row("who owns Q7", status="conflict", tool="docs",
                needs_archive=True, answer="Sarah", source="glossary.md",
                source_text="Owner: Sarah")
gate("evidence: uncited answer held",
     R.verify_document_answer(_uncited) == (False, ["doc_answer_uncited"]),
     repr(R.verify_document_answer(_uncited)))
gate("evidence: ungrounded answer held",
     "doc_answer_ungrounded" in R.verify_document_answer(_ungrounded)[1],
     repr(R.verify_document_answer(_ungrounded)))
gate("evidence: grounded answer passes",
     R.verify_document_answer(_grounded) == (True, []),
     repr(R.verify_document_answer(_grounded)))
gate("evidence: unknown answer held",
     "doc_answer_unknown" in R.verify_document_answer(_unknown)[1])
gate("evidence: conflict held",
     "doc_answer_conflict" in R.verify_document_answer(_conflict)[1])
gate("evidence: no source text -> unverified, not assumed",
     "doc_answer_unverified" in R.verify_document_answer(
         row("x", status="done", tool="docs", needs_archive=True,
             answer="Sarah", source="glossary.md"))[1])
gate("evidence: unverified answer escalates under docs=escalate",
     R.route(_ungrounded, "escalate")[0]
     and "doc_unverified_escalate" in R.route(_ungrounded, "escalate")[1],
     repr(R.route(_ungrounded, "escalate")))
gate("evidence: unverified answer is not local-safe under docs=local",
     "doc_unverified_local" in R.route(_uncited, "local")[1],
     repr(R.route(_uncited, "local")))

# -- write-shape anchoring / task knowledge payload ------------------------
gate("write: 'book a meeting' is not a knowledge write",
     not R.guard_write_knowledge(row("book a meeting with the team tomorrow")))
gate("write: 'set aside money' is not a knowledge write",
     not R.guard_write_knowledge(row("set aside 200 for rent")))
gate("write: question containing 'set aside' is not a write",
     not R.guard_write_knowledge(
         row("how much money is set aside for the second version of the plan")))
gate("write: knowledge payload still flagged",
     R.guard_write_knowledge(row("add the population of uruguay to my notes")))
gate("write: task to explain merge sort flagged",
     R.guard_write_knowledge(row("create a task to explain merge sort")))
gate("write: task to buy milk stays local",
     not R.guard_write_knowledge(row("create a task to buy milk")))

# -- record-shaped questions are not world knowledge ----------------------
gate("question: 'what tasks are open' not world knowledge",
     not R.question_world_knowledge(
         row("what tasks are open", reason="nonexistent", tool="tasks",
             store_could_hold=True)))
gate("question: 'phone number of Ana' not world knowledge",
     not R.question_world_knowledge(
         row("what is the phone number of Ana", reason="nonexistent",
             tool="contacts", store_could_hold=True)))
gate("question: 'who wrote dune' still world knowledge",
     R.question_world_knowledge(
         row("who wrote dune", reason="nonexistent", tool="books",
             store_could_hold=True)))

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
