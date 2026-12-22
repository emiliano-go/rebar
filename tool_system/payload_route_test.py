"""Payload detachment at the routing front door: a paste never moves the route.

Run: python3 tool_system/payload_route_test.py
Exit 0 = every gate passes.

The heldout set is (command, pasted body) pairs.  The label of a pair is what
the command alone routes to - no gold tool name is written anywhere, so the
measurement is the property that matters: adding a payload must not change the
routing decision.  It is measured twice on the same pairs, decoder-free:
REBAR_PAYLOAD=0 (the pre-detachment behaviour) and REBAR_PAYLOAD=1.

Routing is exercised through the real RoutingMixin against the core-rs
fastpath.  The tool registry is inline so the suite is hermetic; the
description-based spec override is off (REBAR_SPEC_ROUTE=0) because it is
orthogonal to payload detachment and would otherwise decide ties by prose.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_SPEC_ROUTE"] = "0"     # keyword router only, for this probe
os.environ.pop("REBAR_PAYLOAD", None)

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%s %-52s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))


def _fastpath_lib():
    """The built core-rs library: this checkout, env override, or the main
    checkout a linked worktree shares (git-common-dir)."""
    cands = [os.environ.get("REBAR_FASTPATH_LIB", ""),
             os.path.join(ROOT, "core-rs", "target", "release",
                          "librebar_core.so")]
    try:
        import subprocess
        common = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--git-common-dir"],
            text=True, stderr=subprocess.DEVNULL).strip()
        main = os.path.dirname(os.path.abspath(os.path.join(ROOT, common)))
        cands.append(os.path.join(main, "core-rs", "target", "release",
                                  "librebar_core.so"))
    except Exception:
        pass
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


_LIB = _fastpath_lib()
if _LIB is None:
    print("SKIP: core-rs fastpath library not built "
          "(cargo build --release --manifest-path core-rs/Cargo.toml)")
    sys.exit(0)
os.environ.setdefault("REBAR_FASTPATH_LIB", _LIB)

from core_py import payload as P  # noqa: E402
from core_py.routing import RoutingMixin  # noqa: E402

# A small stand-in registry: specs carry only the fields the router reads.
TOOLS = {
    "shopping": {
        "keywords": ["shopping", "list", "buy", "groceries", "milk", "eggs"],
        "nouns": {"specific": ["milk", "eggs", "bread"], "generic": ["item"]},
        "verbs": {"create": ["add"], "delete": ["remove"],
                  "query": ["show"]},
        "actions": ["create", "delete", "query"],
        "fields": {"item": "keyword"},
        "description": "Shopping list items to buy."},
    "meetings": {
        "keywords": ["meeting", "schedule", "appointment", "calendar", "call"],
        "nouns": {"specific": ["standup", "dentist"], "generic": ["meeting"]},
        "verbs": {"create": ["schedule"]}, "actions": ["create"],
        "fields": {"title": "keyword", "date": "date", "time": "time",
                   "who": "person"},
        "description": "Meetings and appointments with a person, date, time."},
    "tasks": {
        "keywords": ["task", "todo", "chore"],
        "nouns": {"specific": ["errand"], "generic": ["task"]},
        "verbs": {"create": ["add"], "query": ["show"]},
        "actions": ["create", "query"], "fields": {"title": "keyword"},
        "description": "Tasks and to-dos."},
    "notes": {
        "keywords": ["note", "notes", "jot"],
        "nouns": {"specific": ["idea"], "generic": ["note"]},
        "verbs": {"create": ["jot", "save"]}, "actions": ["create", "query"],
        "fields": {"body": "keyword"}, "description": "Notes and ideas."},
    "issues": {
        "keywords": ["issue", "bug", "ticket", "crash"],
        "nouns": {"specific": ["regression"], "generic": ["issue"]},
        "verbs": {"create": ["file", "create"]}, "actions": ["create"],
        "fields": {"title": "keyword"}, "description": "Issues and bugs."},
    "expenses": {
        "keywords": ["expense", "spent", "paid", "coffee", "lunch"],
        "nouns": {"specific": ["coffee", "lunch"], "generic": ["expense"]},
        "verbs": {"create": ["log"]}, "actions": ["create"],
        "fields": {"item": "keyword", "amount": "money"},
        "description": "Money spent, by item and amount."},
    "contacts": {
        "keywords": ["contact", "phone", "email"],
        "nouns": {"specific": ["phone"], "generic": ["contact"]},
        "verbs": {"create": ["add"]}, "actions": ["create"],
        "fields": {"name": "person", "email": "keyword"},
        "description": "People and their contact details."},
    "books": {
        "keywords": ["book", "reading", "library", "novel"],
        "nouns": {"specific": ["novel"], "generic": ["book"]},
        "verbs": {"create": ["add"]}, "actions": ["create"],
        "fields": {"title": "keyword"}, "description": "Books and reading."},
}


class Harness(RoutingMixin):
    """The router alone: routing reads tools + the core-rs fastpath."""

    def __init__(self, tools=TOOLS):
        self.tools = tools
        self._dkw = None
        self._turn_titles = {}

    def _stored_title(self, tool, low):
        return None

    def _routine_tool(self, toks):
        return None


ctl = Harness()


def norm(route):
    """Comparable form: a tool name, None, or the ambiguity set."""
    if isinstance(route, dict):
        return ("ambiguous", tuple(sorted(route.get("ambiguous_tools") or [])))
    return route


def route_with(text, payload_on):
    os.environ["REBAR_PAYLOAD"] = "1" if payload_on else "0"
    try:
        return ctl.route(text)
    finally:
        os.environ["REBAR_PAYLOAD"] = "1"


# -- the heldout set -------------------------------------------------------
ARTICLE = ("The quarterly report mentions meeting notes, an expense for "
           "coffee, a book about shopping, a contact phone number, an open "
           "bug and a task list. ") * 90
TRACE = ('Traceback (most recent call last):\n'
         '  File "/srv/app/cart.py", line 12, in <module>\n'
         '    checkout()\n'
         '  File "/srv/app/cart.py", line 8, in checkout\n'
         '    raise ValueError("call failed")\n'
         'ValueError: call failed\n') * 40
DIFF = ("diff --git a/report.md b/report.md\n--- a/report.md\n"
        "+++ b/report.md\n@@ -1,3 +1,4 @@\n"
        "-The meeting was scheduled\n+The book was returned\n context\n") * 120
CODE = ("```python\n# meeting expense contact bug shopping book\n"
        + "x = 1\n" * 300 + "```")

# (command, pasted body).  Joins cycle through the three ways people paste:
# on a new line, after a colon, inline.
CASES = [
    ("add a task to call the dentist", ARTICLE),
    ("what is on my shopping list", ARTICLE),
    ("schedule a meeting with Leo tomorrow at 3", TRACE),
    ("log an expense for coffee", DIFF),
    ("save these notes", ARTICLE),
    ("create an issue from this stack trace", TRACE),
    ("add a contact for Ana", ARTICLE),
    ("add the book Dune to my reading list", ARTICLE),
    ("remove milk from my shopping list", DIFF),
    ("jot down this idea", ARTICLE),
    ("file a bug for this crash", TRACE),
    ("add eggs to my shopping list", CODE),
    ("schedule a dentist appointment", ARTICLE),
    ("show me my notes", ARTICLE),
    ("add a task", ARTICLE),
    ("log lunch in expenses", ARTICLE),
    ("add a contact with email ana@example.com", ARTICLE),
    ("add a novel to my library", ARTICLE),
    ("show tasks", ARTICLE),
    ("schedule a standup", ARTICLE),
]
JOINS = ("\n\n", ": ", " ")

# -- measure ---------------------------------------------------------------
rows = []
agree_base = agree_det = 0
for i, (cmd, body) in enumerate(CASES):
    full = cmd + JOINS[i % len(JOINS)] + body
    label = route_with(cmd, True)
    base = route_with(full, False)
    det = route_with(full, True)
    view = ctl._route_payload
    ok_b = norm(base) == norm(label)
    ok_d = norm(det) == norm(label)
    agree_base += ok_b
    agree_det += ok_d
    rows.append((cmd, label, base, det, ok_b, ok_d, view))

for cmd, label, base, det, ok_b, ok_d, view in rows:
    print("  %-42s want=%-10s base=%-10s det=%-10s rt=%3d%s%s" % (
        cmd[:42], label, base, det, P.utf8_len(view.routing_text),
        "" if ok_b else "  BASE-MISS", "" if ok_d else "  DET-MISS"))

n = len(CASES)
base_acc = 100.0 * agree_base / n
det_acc = 100.0 * agree_det / n
print("routing agreement: baseline %.1f%% (%d/%d) -> detached %.1f%% (%d/%d)"
      % (base_acc, agree_base, n, det_acc, agree_det, n))

gate("detached routing accuracy >= 95%", det_acc >= 95.0, "%.1f%%" % det_acc)
gate("detachment does not lose to the baseline", agree_det >= agree_base,
     "%d vs %d" % (agree_det, agree_base))

# -- every case: short view, no lost evidence -----------------------------
for cmd, _label, _base, _det, _ob, _od, view in rows:
    rt = view.routing_text
    gate("routing view <= 120 bytes: " + cmd[:30],
         P.utf8_len(rt) <= 120, P.utf8_len(rt))
    gate("payload reattaches exactly: " + cmd[:30],
         view.reattach(rt) == view.original)
    gate("payload spans verbatim: " + cmd[:30],
         all(view.original[s.start:s.end] == s.text for s in view.spans))
    gate("payload hashes hold: " + cmd[:30],
         all(s.sha256 == P._sha(s.text) for s in view.spans))

# -- the routing decision is the only thing that changes ------------------
# A payload may not invent a tool: with no command in the request, routing
# must not land on a tool the paste merely mentions.
bare = route_with(ARTICLE, True)
gate("a bare pasted article names no tool", bare is None, bare)

# -- short requests are untouched ----------------------------------------
SHORT = ["add milk to my shopping list",
         "schedule a meeting with Leo tomorrow at 3",
         "what is on my shopping list",
         "show me my notes",
         "add a task",
         "log an expense for coffee",
         "add a contact for Ana",
         "add the book Dune to my reading list",
         "remove milk from my shopping list",
         "file a bug for this crash"]
for text in SHORT:
    on = route_with(text, True)
    off = route_with(text, False)
    gate("short request unchanged: " + text[:34], norm(on) == norm(off),
         "%r vs %r" % (on, off))

# -- typed slots survive the routing pass --------------------------------
mixed = "add a task\n\nsee https://example.com/x and core_py/routing.py\n" + ARTICLE
route_with(mixed, True)
mv = ctl._route_payload
gate("routing view keeps url/path slots", bool(mv.urls) and bool(mv.paths),
     [s.kind for s in mv.spans][:6])
gate("routing view is short for a mixed paste", P.utf8_len(mv.routing_text) <= 120,
     P.utf8_len(mv.routing_text))
gate("mixed paste reattaches exactly", mv.reattach(mv.routing_text) == mixed)

print("%d gate(s) failed" % len([1 for _n, ok in GATES if not ok]))
sys.exit(1 if any(not ok for _n, ok in GATES) else 0)
