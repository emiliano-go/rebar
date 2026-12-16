"""Routing-vocabulary snapshot: vocab.json parity + route() golden.

Stage 1 of the routing-vocabulary migration (shared.py banks ->
tool_system/fixtures/vocab.json). Freezes behavior so the move is provably
identical:

  1. Vocab parity - vocab.json lists equal core_py.shared banks exactly
     (content and order).
  2. Route golden - for every verb in CREATE/EDIT/DELETE/QUERY and every
     question word, one template sentence; route() verdict must match the
     golden recorded against the pre-migration inline banks.

Run with the venv python (no pytest in .venv). Exit 0 iff all gates green.
Hermetic: REBAR_TOTEM=0, fresh REBAR_DATA_ROOT, REBAR_SPEC_ROUTE=off
(spec routing would add nondeterminism from spec BM25).
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # core_py lives at the repo root
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes here
TMP_DATA = tempfile.mkdtemp(prefix="rebar_snapshot_test_")
os.environ["REBAR_DATA_ROOT"] = TMP_DATA  # NEVER the real tool_data
os.environ["REBAR_SPEC_ROUTE"] = "off"

import core_py.shared as shared
import rebartools.tool_ctl as tool_ctl

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


# --- 1. vocab.json parity with shared.py banks -----------------------
# shared banks are tuples; JSON is lists — compare as tuples (order matters).
vocab = json.load(open(os.path.join(HERE, "fixtures", "vocab.json")))
_cv = vocab.get("CREATE_VERBS", vocab.get("create_verbs"))
_ev = vocab.get("EDIT_VERBS", vocab.get("edit_verbs"))
_dv = vocab.get("DELETE_VERBS", vocab.get("delete_verbs"))
_qv = vocab.get("QUERY_VERBS", vocab.get("query_verbs"))
_qw = vocab.get("QUESTION_WORDS", vocab.get("question_words",
        vocab.get("_QUESTION_WORDS", vocab.get("_question_words"))))
gate("vocab create_verbs == shared.CREATE_VERBS",
     tuple(_cv) == shared.CREATE_VERBS,
     "json=%s shared=%s" % (_cv[:3], shared.CREATE_VERBS[:3]))
gate("vocab edit_verbs == shared.EDIT_VERBS",
     tuple(_ev) == shared.EDIT_VERBS)
gate("vocab delete_verbs == shared.DELETE_VERBS",
     tuple(_dv) == shared.DELETE_VERBS)
gate("vocab query_verbs == shared.QUERY_VERBS",
     tuple(_qv) == shared.QUERY_VERBS)
gate("vocab question_words == shared._QUESTION_WORDS",
     tuple(_qw) == shared._QUESTION_WORDS)

# --- 2. route() golden: one sentence per bank entry ------------------
# Templates keep the noun constant so only the verb varies. Golden was
# RECORDED from actual route() output (REBAR_SPEC_ROUTE=off); parity was
# verified 58/58 identical against the pre-migration git worktree.
# The "meeting" noun dominates: only spend/spent/paid classify as expenses.
ctl = tool_ctl.ToolCtl(user="snap", data=TMP_DATA)

golden = {}
for v in shared.CREATE_VERBS:
    want = "expenses" if v in ("spend", "spent", "paid") else "meetings"
    golden["%s 20 dollars groceries meeting" % v] = want
for v in shared.EDIT_VERBS:
    golden["%s the meeting to friday morning" % v] = "meetings"
for v in shared.DELETE_VERBS:
    golden["%s the meeting on friday" % v] = "meetings"
for v in shared.QUERY_VERBS:
    golden["%s did i spend on food" % v] = "expenses"
for w in shared._QUESTION_WORDS:
    golden["%s is the meeting on friday" % w] = "meetings"

bad = 0
for sent, want in golden.items():
    got = ctl.route(sent)
    val = got["ambiguous_tools"] if isinstance(got, dict) else got
    if val != want:
        bad += 1
        print("  MISMATCH %r want=%r got=%r" % (sent, want, val))
gate("route golden %d sentences" % len(golden), bad == 0, "%d mismatched" % bad)

print("FAILS: %d / %d sentences" % (bad, len(golden)))
sys.exit(1 if (fails or bad) else 0)
