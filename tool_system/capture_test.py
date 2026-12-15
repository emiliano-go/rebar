"""Capture journal test - the songe loop's recording half.

Model-free: the decoder is stubbed, so this pins the four recording points
in tool_ctl._intent_fallback and nothing else.

  1. journal off  -> a turn writes no file at all
  2. accepted     -> one "accepted" row carrying the replay verdict
  3. copy reject  -> "copy_rejected" row (never learned from)
  4. no proposal  -> "no_proposal" row (the coverage signal)
  5. replay fails -> "rejected" row
  6. export()     -> accepted repairs become deduped training rows
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.capture as capture
import intent_decoder
import rebartools.tool_ctl as tool_ctl

ROOT = "/tmp/rebar_suites/capture_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)
JOURNAL = os.path.join(ROOT, "journal", "capture.jsonl")

fails = []


def chk(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name
          + (("\n       " + extra) if (extra and not cond) else ""))
    if not cond:
        fails.append(name)


ANSWER = {}


def fake_decode(text, max_new=200, constrain=None):
    return ANSWER.get(text.lower().strip(), text)  # identity = no proposal


intent_decoder.decode = fake_decode
intent_decoder.available = lambda: True
os.environ["REBAR_DECODER"] = "1"

ctl = tool_ctl.ToolCtl(data=DATA)
abstain = {"status": "abstain", "reason": "no_action", "tool": "shopping"}

# 1. off by default: a turn writes nothing, not even the directory
os.environ.pop("REBAR_CAPTURE", None)
ctl._intent_fallback("add mlik to my shopping list", dict(abstain))
chk("journal off writes nothing",
    capture.read(JOURNAL) == [] and not os.path.exists(JOURNAL))

os.environ["REBAR_CAPTURE"] = JOURNAL

# 2. an accepted repair is journalled with the replay verdict
TEXT = "add mlik to my shopping list"
ANSWER[TEXT] = "add milk to my shopping list"
r = ctl._intent_fallback(TEXT, dict(abstain))
rows = capture.read(JOURNAL)
chk("accepted repair recorded",
    len(rows) == 1 and rows[0]["verdict"] == "accepted"
    and rows[0]["proposal"] == "add milk to my shopping list",
    json.dumps(rows, indent=2))
chk("accepted row carries the replay",
    rows and rows[0].get("replay", {}).get("status") in
    ("done", "pending_confirm"),
    json.dumps(rows[0].get("replay") if rows else None))
chk("accepted repair actually reached a tool",
    r.get("proposed_by") == "rebar_intent" and r.get("status") != "abstain",
    json.dumps(r, indent=2))

# 3. the contract rejects a wrong template before the copy gate; it is
#    journalled as such. These are
#    different words from #2 on purpose: those were repaired and accepted, so
#    the loop now replays them instead of asking the model again, and they never
#    reach the copy gate a second time (see songe_loop_test).
TEXT3 = "add bred to my shopping list"
# Non-template invention: hybrid slot repair aligns only template-shaped
# proposals, so this still reaches the copy gate unrepaired and is refused
# (a template-shaped invention like 'add avocado...' is now hybrid-rescued
# to a source span before the gate, by design - see organ/hybrid.py).
ANSWER[TEXT3] = "fetch avocado juice please"
ctl._intent_fallback(TEXT3, dict(abstain))
rows = capture.read(JOURNAL)
chk("contract-rejected row recorded",
    len(rows) == 2 and rows[-1]["verdict"] == "contract_rejected",
    json.dumps(rows[-1:], indent=2))

# 4. a silent decoder is the coverage signal (the model had no words)
TEXT4 = "add sugar to my shopping list"
ANSWER[TEXT4] = ""
ctl._intent_fallback(TEXT4, dict(abstain))
rows = capture.read(JOURNAL)
chk("no-proposal row recorded",
    len(rows) == 3 and rows[-1]["verdict"] == "no_proposal")

# 5. a copy-clean repair that still fails a gate
TEXT5 = "remove zz from my shopping list"
ANSWER[TEXT5] = "remove zzz from my shopping list"
ctl._intent_fallback(TEXT5, dict(abstain))
rows = capture.read(JOURNAL)
chk("rejected replay recorded",
    len(rows) == 4 and rows[-1]["verdict"] == "rejected",
    json.dumps(rows[-1:], indent=2))

# 6. export: accepted only, deduped, in intent_data's row shape
ctl._intent_fallback(TEXT, dict(abstain))  # a duplicate of #2
OUT = os.path.join(ROOT, "rows.jsonl")
n = capture.export(OUT)
exported = [json.loads(l_) for l_ in open(OUT)]
chk("export keeps only accepted repairs", n == 1, "n=%d" % n)
chk("export deduped the repeat", len(exported) == 1, json.dumps(exported))
chk("export row is intent_data shaped",
    exported and set(exported[0]) == {"text", "target"}
    and exported[0]["text"] == TEXT,
    json.dumps(exported))

# 7. an unknown verdict is a bug in the caller, not silent data corruption
try:
    capture.record("x", "no_action", "made_up")
    ok = False
except ValueError:
    ok = True
chk("unknown verdict raises", ok)

print("capture test: %d fail" % len(fails))
sys.exit(1 if fails else 0)
