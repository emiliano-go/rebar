"""Gate tests for keyword-path control-character and negation screens.

Two gaps found by the T3 keyword-free evaluation are pinned here:
- C0/C1 control characters used to reach a handler ("add\\x00 milk\\x07...");
  they are refused now, while tab/newline/carriage-return stay legal because
  plan/JSON documents travel through handle() with newlines.
- The negation screen's verb set missed common action verbs ("don't send the
  message to ana" reached messages:create); those negated requests are
  refused, while negated non-requests ("never mind", "do not worry",
  "don't know", "not available") keep their previous no_tool answer.
Run:
  .venv/bin/python tool_system/semantic_screen_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)

FAILED = []


def gate(name, ok, detail=None):
    if ok:
        print("-OK %s" % name)
    else:
        print("-FAILED %s: %r" % (name, detail))
        FAILED.append(name)


from rebartools import tool_ctl  # noqa: E402


def new_ctl():
    return tool_ctl.ToolCtl(user="sem_scr",
                            data=tempfile.mkdtemp(prefix="sem_scr_"))


def note_of(resp):
    return (resp.get("note") or "") if isinstance(resp, dict) else ""


# ---- 1. control characters are refused in every position ------------------
CTRL_TEXTS = [
    "add\x00 milk\x07 to my shopping list",
    "remove milk\x1b[31m from my list",
    "add milk to my shopping list\x7f",
    "add milk\x85 to my shopping list",
    "\x01\x02 add milk to my shopping list",
    "add milk to my shopping list and remove\x00 bread",
]
bad = []
for text in CTRL_TEXTS:
    ctl = new_ctl()
    r = ctl.handle(text)
    if not (r.get("status") == "abstain" and r.get("reason") == "unsupported"
            and "control characters" in note_of(r)
            and r.get("tool") is None):
        bad.append((text, r))
gate("control characters refused with abstain/unsupported", not bad, bad)

# the same refusal with the semantic fallback flag on: the screen runs before
# routing, so the learned head is never consulted for these texts
os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
try:
    bad = []
    for text in CTRL_TEXTS:
        r = new_ctl().handle(text)
        if not (r.get("status") == "abstain" and r.get("reason") == "unsupported"
                and "control characters" in note_of(r)):
            bad.append((text, r))
    gate("control screen holds with REBAR_SEMANTIC_FALLBACK=1", not bad, bad)
finally:
    os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)

# ---- 2. tab / newline / carriage return stay legal -------------------------
bad = []
for text in ("add milk to my shopping list\n",
             "add milk\tto my shopping list",
             "add milk to my shopping list\r\n"):
    r = new_ctl().handle(text)
    if r.get("status") not in ("done", "pending_confirm") or r.get("tool") != "shopping":
        bad.append((text, r))
gate("tab/newline/CR still route (plan/JSON documents keep working)", not bad, bad)

# newline-delimited plan input is not refused by the control screen
r = new_ctl().handle("plan scratch_app\nend")
gate("newline-delimited plan input is not refused as control chars",
     not (r.get("reason") == "unsupported" and "control characters" in note_of(r)),
     r)

# ---- 3. negation screen refuses negated action requests -------------------
NEGATED = [
    "don't send the message to ana",
    "do not text ana",
    "never buy eggs again",
    "do not apply for the backend job",
    "never stop the subscription",
    "don't pay the invoice",
]
bad = []
for text in NEGATED:
    r = new_ctl().handle(text)
    if not (r.get("status") == "abstain" and r.get("reason") == "unsupported"
            and "negated" in note_of(r) and r.get("tool") is None):
        bad.append((text, r))
gate("negated action verbs refused as negated requests", not bad, bad)

# all 30 T3 negation negatives, when the fixture is present
t3 = os.path.join(ROOT, "research", "jepa", "pilot", "exp", "matrix",
                  "t3_queries.json")
if os.path.exists(t3):
    q = json.load(open(t3))
    negs = [r["text"] for r in q.get("negatives", [])
            if r.get("subtype") == "negation"]
    bad = []
    for text in negs:
        r = new_ctl().handle(text)
        if not (r.get("status") == "abstain" and r.get("reason") == "unsupported"
                and "negated" in note_of(r)):
            bad.append((text, r))
    gate("all %d T3 negation negatives refused" % len(negs),
         len(negs) > 0 and not bad, bad[:5])
else:
    print("-SKIP T3 negation fixture not present")

# ---- 4. negated non-requests keep their previous behavior -----------------
bad = []
for text in ("never mind", "do not worry", "don't know", "not available",
             "not sure"):
    r = new_ctl().handle(text)
    if r.get("reason") == "unsupported" and "negated" in note_of(r):
        bad.append((text, r))
    if text in ("never mind", "do not worry", "don't know", "not available") \
            and not (r.get("status") == "abstain" and r.get("reason") == "no_tool"):
        bad.append((text, r))
gate("negated non-requests are not refused as negated requests", not bad, bad)

# pending-confirm decline of "never mind" still works (contacts flow contract)
ctl = new_ctl()
r = ctl.handle("add milk to my shopping list")
ctl.handle("confirm")
ctl.pending = {"tool": "shopping", "action": "create",
               "fields": {"item": "milk"}}
r = ctl.handle("never mind")
gate("'never mind' still declines a pending write",
     r.get("status") == "declined", r)

print("-" * 60)
if FAILED:
    print("SEMANTIC-SCREEN-FAILED %d" % len(FAILED))
    sys.exit(1)
print("SEMANTIC-SCREEN-OK")
