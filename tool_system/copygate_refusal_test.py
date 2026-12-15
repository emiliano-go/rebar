#!/usr/bin/env python3
"""The copy gate as a tripwire, and whether a drop can be audited.

`extract` builds every argument by slicing the user's own text - `_phrase` and `_after`
both return contiguous spans - so for a free-text field the doctrine holds by
construction rather than by check, and the substring test at the end is a tripwire
rather than the mechanism. That distinction is worth measuring, because it moves where
the risk lives: if the gate cannot fire for a sliced field, a wrong argument comes from
choosing the wrong span and not from the gate failing to catch an invention, which is
why the selector in `spanselect.py` is the half that matters (plan section 2.15).

The second question is what a firing gate leaves behind. A refused value used to be
dropped with `continue`, so "the person did not say it" and "the person said something
else" were the same silence to every caller. `extract(..., refused=[...])` records the
drop, and each record is deliberately checkable by someone who does not trust the
caller: the claim is only that the text does not contain that value, and anyone can
test it.

The gates are ordered by what would hurt most if it broke: the record must not change
what is accepted, a recorded claim must be true, and an exempt value must never be
slandered as a refusal.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                "rebar-mcp"))
_ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eclipse", "src")
if os.path.isdir(_ecl):
    sys.path.insert(0, _ecl)

import mcp_client as mc
from rebartools.tool_ctl import ToolCtl

# The gates below stub mc._phrase, which only the Python extractor
# consults; the Rust binder binds spans by construction and is
# covered by its own IR tests in mcp_client_test.py.
os.environ["REBAR_RUST_BIND"] = "0"

CHECKED = []
FAILS = []
ctl = ToolCtl(user="default", data="/tmp/copygate_test_data")


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def fn(name, desc, props, required=()):
    """The inner function object: `extract` reads `parameters` off it directly."""
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "required": list(required),
                           "properties": props}}


EXPENSE = fn("expenses_log", "Log an expense amount.",
             {"amount": {"type": "number", "description": "amount spent"},
              "note": {"type": "string", "description": "note"}}, ["amount"])
ISSUE = fn("github_create_issue", "Open an issue with a title and an assignee.",
           {"title": {"type": "string", "description": "issue title"},
            "assignee": {"type": "string", "description": "who owns it"}},
           ["title"])
READ = fn("filesystem_read_file", "Read a file from disk.",
          {"path": {"type": "string", "description": "path to the file"}}, ["path"])
COST = fn("expenses_log", "Log what was spent.",
          {"cost": {"type": "string", "description": "amount of money spent"}},
          ["cost"])

# label, text, tool, the fields that must be the person's own words
BATTERY = [
    ("expense note", "log 129 for the plumber, note it was urgent", EXPENSE, ["note"]),
    ("issue title", "open an issue titled login page returns 500 and assign to sam",
     ISSUE, ["title", "assignee"]),
    ("file path", "read /tmp/notes.txt please", READ, ["path"]),
    ("note again", "spent 45 on coffee, note reimbursable", EXPENSE, ["note"]),
    ("issue with body", "open an issue titled slow login, body the page times out",
     ISSUE, ["title"]),
    ("path again", "open /etc/hosts and read it", READ, ["path"]),
]


def main():
    print("\n-- the record changes nothing --------------------------------")

    same = True
    detail = None
    for label, text, tool, _ in BATTERY:
        quiet, quiet_missing = mc.extract(ctl, text, tool)
        loud = []
        recorded, loud_missing = mc.extract(ctl, text, tool, refused=loud)
        if quiet != recorded or quiet_missing != loud_missing:
            same = False
            detail = (label, quiet, recorded, quiet_missing, loud_missing)
            break
    gate("asking for a record returns the same arguments and gaps", same, detail)

    print("\n-- the doctrine, over a battery that actually slices --------------")

    slices = []
    for label, text, tool, fields in BATTERY:
        args, _missing = mc.extract(ctl, text, tool)
        for field in fields:
            if field in args and isinstance(args[field], str):
                slices.append((label, field, args[field],
                               args[field].lower() in text.lower()))
    gate("the battery produced free-text arguments at all", len(slices) >= 3,
         slices)
    gate("each of them is a contiguous span of what the person said",
         all(row[3] for row in slices), slices)

    print("\n-- the tripwire fires, and leaves a checkable record --------------")

    # The cue table is emptied and `_phrase` stubbed so the gate is reached on
    # purpose: the point is the gate's behaviour, not the extractor's routing.
    # "note" has to appear in the text for a free-text field to be offered at all:
    # the field's name is its cue, which is how a title is never invented. The two
    # stubs below then differ only in whether their value is in there.
    STUB_TEXT = "log 129 for the plumber, note it was urgent"
    real_phrase, real_cues = mc._phrase, mc.FIELD_CUES
    try:
        mc.FIELD_CUES = {}
        mc._phrase = lambda text, hint="": "electrician"
        absent = []
        args, _missing = mc.extract(ctl, STUB_TEXT, EXPENSE, refused=absent)

        mc._phrase = lambda text, hint="": "plumber"
        present = []
        kept, _missing = mc.extract(ctl, STUB_TEXT, EXPENSE, refused=present)
    finally:
        mc._phrase, mc.FIELD_CUES = real_phrase, real_cues

    gate("a value the person did not say is dropped", "note" not in args, args)
    gate("and recorded rather than lost",
         [r.get("argument") for r in absent] == ["note"], absent)
    gate("the record names the value it dropped",
         [r.get("value") for r in absent] == ["electrician"], absent)
    gate("the claim in it is one a third party can check",
         all(r["value"].lower() not in STUB_TEXT.lower()
             for r in absent), absent)
    gate("a value that is a slice is kept, and not recorded",
         kept.get("note") == "plumber" and present == [], (kept, present))

    print("\n-- the exemption is not slandered ---------------------------------")

    normalised = []
    args, _missing = mc.extract(ctl, "spent $1,299.50 on chairs", COST,
                               refused=normalised)
    gate("a derived figure is accepted whatever its string form",
         "cost" in args, args)
    gate("and never reported as a refusal", normalised == [], normalised)

    print("\n-- the account the person is given --------------------------------")

    # The trace is the person's only account of the turn, so it may not claim more than
    # the gate enforced. A dropped value was covered by "every argument came from your
    # words" - true of the arguments, false of the turn (section 2.29).
    wrap = lambda inner: {"type": "function", "function": inner}  # noqa: E731
    stubbed = "log 129 for the plumber, note it was urgent"
    real_phrase, real_cues = mc._phrase, mc.FIELD_CUES
    try:
        mc.FIELD_CUES = {}
        mc._phrase = lambda text, hint="": "electrician"
        dropped = mc.turn(ctl, stubbed, [wrap(EXPENSE)], [])
    finally:
        mc._phrase, mc.FIELD_CUES = real_phrase, real_cues
    gate("a turn still makes its call when an optional value was dropped",
         isinstance(dropped, dict) and bool(dropped.get("tool_calls")), dropped)
    trace = (dropped or {}).get("trace", "")
    gate("the account names the dropped value instead of claiming every "
         "argument came from your words",
         "electrician" in trace
         and "every argument came from your words" not in trace, trace)
    sent = ""
    if dropped and dropped.get("tool_calls"):
        sent = dropped["tool_calls"][0]["function"]["arguments"]
    gate("and the call agrees with the account: that argument is absent",
         '"note"' not in sent and '"amount"' in sent, sent)

    plain = mc.turn(ctl, "log 129 for the plumber", [wrap(EXPENSE)], [])
    gate("a turn with nothing dropped keeps the plain account",
         isinstance(plain, dict)
         and "every argument came from your words" in (plain or {}).get("trace", ""),
         (plain or {}).get("trace"))

    print("\n-- the measurement -------------------------------------------------")

    trips = 0
    for label, text, tool, _ in BATTERY:
        seen = []
        mc.extract(ctl, text, tool, refused=seen)
        trips += len(seen)
    print("  the real battery tripped the gate %d times in %d rows"
          % (trips, len(BATTERY)))
    print("  (0 is the finding, not a failure: a sliced field cannot fail the")
    print("   substring test, so the gate is a tripwire and the selector is the")
    print("   half that decides which span)")

    print("")
    if FAILS:
        print("COPYGATE-FAILED: %d of %d gate(s)" % (len(FAILS), len(CHECKED)))
        return 1
    print("COPYGATE-OK: %d gate(s), 0 failed" % len(CHECKED))
    return 0


if __name__ == "__main__":
    sys.exit(main())
