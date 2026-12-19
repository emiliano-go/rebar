"""The songe loop's forgetting-free half: a repaired phrasing stops costing.

The capture journal records what the model failed to read, as training data for
a cycle that has not run. This measures the other half, the one that pays today:
a phrasing the gates accepted once is answered from that lesson on the next
attempt, without asking the model at all.

The claim is a count, not a feeling. The decoder is stubbed and counted, so
"the loop closed" means the counter did not move:

  1. first turn        decoder called once, answer reached a tool, lesson kept
  2. same words again  decoder called zero times, same answer, named as replayed
  3. reworded          decoder called again - a lesson covers its sentence
  4. lesson gone stale replay abstains, the lesson is dropped, model asked
  5. owner outranks    an owner correction of the same question wins
  6. model absent      the lesson answers with REBAR_DECODER unset
  7. inspectable       the file names the phrase, the repair and who taught it
  8. bounded           the store drops its oldest rather than growing forever
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import intent_decoder
# This suite shapes the engine (decoder stub, env flips, REPAIR_LIMIT), so it
# opens the engine in this process: the MCP proxy keeps the engine in its
# server child, where none of that setup is visible.
import engine_inproc as tool_ctl

ROOT = "/tmp/rebar_suites/songe_loop_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

fails = []


def chk(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name
          + (("       " + str(extra)) if extra and not cond else ""))
    if not cond:
        fails.append(name)


# the decoder is the model's half of the loop, stubbed and counted
ANSWER = {}
CALLS = []


def fake_decode(text, max_new=200, constrain=None):
    CALLS.append(text)
    return ANSWER.get(text.lower().strip(), text)  # identity = no proposal


intent_decoder.decode = fake_decode
intent_decoder.available = lambda: True
os.environ["REBAR_DECODER"] = "1"
os.environ.pop("REBAR_CAPTURE", None)   # the journal is not what this measures

ctl = tool_ctl.ToolCtl(data=DATA)
ABSTAIN = {"status": "abstain", "reason": "no_action", "tool": "shopping"}

TEXT = "add mlik to my shopping list"
ANSWER[TEXT] = "add milk to my shopping list"

# 1. the first turn is a repair: the model is asked, the gates accept it, and
#    the sentence is kept
first = ctl._intent_fallback(TEXT, dict(ABSTAIN))
chk("first turn asks the decoder", CALLS == [TEXT], CALLS)
chk("first turn reaches a tool",
    first.get("status") != "abstain"
    and first.get("proposed_by") == "rebar_intent",
    json.dumps(first, indent=1)[:400])
chk("the lesson is kept",
    ctl._learned_repair(TEXT) == "add milk to my shopping list",
    ctl.learned_repairs())

# 2. the same words again cost nothing: this is the loop closing
CALLS.clear()
second = ctl._intent_fallback(TEXT, dict(ABSTAIN))
chk("second turn asks the decoder zero times", CALLS == [], CALLS)
chk("second turn answers the same thing",
    second.get("status") == first.get("status")
    and second.get("tool") == first.get("tool"),
    json.dumps(second, indent=1)[:400])
chk("second turn says where the answer came from",
    second.get("proposed_by") == "learned repair"
    and second.get("original") == TEXT,
    second.get("proposed_by"))

# 3. a lesson is not a generalisation: different words still ask the model
CALLS.clear()
# A reworded request that the contract can accept once repaired: the
# probe found that a canonical "put ..." is refused by the contract
# unless the original words carry the same verb, so reusing "put" here
# tested the contract rather than the loop.
# The reworded sentence must differ in its words and still repair into a
# canonical the contract accepts: "too" is an adverb the contract does not
# admit after the list noun, so using it tested the contract, not the loop.
OTHER = "add mlik to my shopping lst"
ANSWER[OTHER] = "add milk to my shopping list"
ctl._intent_fallback(OTHER, dict(ABSTAIN))
chk("reworded phrasing still asks the decoder", CALLS == [OTHER], CALLS)
chk("reworded phrasing learned its own lesson",
    ctl._learned_repair(OTHER) == "add milk to my shopping list")

# 4. a lesson that stops being true is dropped, not served. The lesson here was
#    kept for words whose repair no longer answers anything, which is what a
#    deleted record or a changed field leaves behind.
STALE = "get rid of the submarine"
ANSWER[STALE] = "delete the submarine"
ctl._remember_repair(STALE, "delete the submarine", "shopping")
chk("a lesson that does not answer can be stored",
    ctl._learned_repair(STALE) == "delete the submarine")
CALLS.clear()
stale = ctl._intent_fallback(STALE, dict(ABSTAIN))
chk("a stale lesson falls back to the decoder", CALLS == [STALE], CALLS)
chk("a stale lesson is forgotten", ctl._learned_repair(STALE) is None,
    ctl.learned_repairs())
chk("a stale lesson does not answer",
    stale.get("proposed_by") != "learned repair",
    stale.get("proposed_by"))

# 5. the owner's instruction outranks a lesson the model earned
Q = "add mlik to my shopping list"
json.dump([{"kind": "intent", "phrase": Q, "tool": "expenses",
            "was": "shopping", "subject": None, "shape": None,
            "created": "2026-12-08T00:00:00", "source": "owner"}],
          open(os.path.join(ctl.data, "intent_corrections.json"), "w"))
ctl._corrections_cache = None          # the file changed under the cache
CALLS.clear()
owned = ctl.handle(Q)
chk("an owner correction is not overruled by a learned repair",
    (owned.get("tool") or "") == "expenses"
    or owned.get("reason") in ("no_value", "no_subject"),
    json.dumps(owned, indent=1)[:400])
chk("the lesson is still there for when it is not corrected",
    ctl._learned_repair(Q) == "add milk to my shopping list")
os.remove(os.path.join(ctl.data, "intent_corrections.json"))
ctl._corrections_cache = None

# 6. the lesson survives the model being absent
os.environ.pop("REBAR_DECODER", None)
CALLS.clear()
alone = ctl._intent_fallback(TEXT, dict(ABSTAIN))
chk("the lesson answers with the repairer switched off",
    alone.get("proposed_by") == "learned repair", alone.get("proposed_by"))
chk("and the model is not consulted", CALLS == [], CALLS)
os.environ["REBAR_DECODER"] = "1"

# 7. inspectable: who taught it, what it means, which words
rows = ctl.learned_repairs()
row = [r for r in rows if r["phrase"] == TEXT]
chk("the lesson names its phrase, repair, tool and source",
    row and set(row[0]) >= {"phrase", "repair", "tool", "source",
                            "created"}
    and row[0]["source"] == "decoder",
    rows)

# 8. bounded: the oldest go rather than the file growing with every typo
ctl.REPAIR_LIMIT = 2
for n in range(3):
    ctl._remember_repair("lesson number %d" % n,
                         "lesson number %d repaired" % n, "shopping")
kept = ctl.learned_repairs()
chk("the store stays bounded", len(kept) == 2, kept)
ctl.REPAIR_LIMIT = 200

# 9. a lesson that keeps earning is told apart from one that was a typo
mine = [r for r in ctl.learned_repairs() if r["phrase"] == TEXT][0]
chk("replaying a lesson counts the times it answered",
    int(mine.get("used") or 0) >= 2 and mine.get("last"), mine)

# 10. bounded, and bounded by use rather than by age: the lesson that answered
#     outlives two newer ones nobody repeated
ctl.REPAIR_LIMIT = 2
ctl._remember_repair("a phrase nobody repeats", "a phrase nobody repeats x",
                     "shopping")
ctl._remember_repair("another nobody repeats", "another nobody repeats x",
                     "shopping")
kept = [r["phrase"] for r in ctl.learned_repairs()]
chk("eviction drops the unused lesson, not the one that answered",
    TEXT in kept and len(kept) == 2, kept)
ctl.REPAIR_LIMIT = 200

# 11. forgettable: one lesson, then the lot. A lesson is the install's guess at
#     what a phrasing meant, so the person who typed it can overrule the guess
#     without hunting for a file.
before = len(ctl.learned_repairs())
gone = ctl.forget_learning(TEXT)
chk("the owner can forget one lesson",
    gone == 1 and ctl._learned_repair(TEXT) is None
    and len(ctl.learned_repairs()) == before - 1,
    (gone, before, len(ctl.learned_repairs())))
chk("forgetting a lesson that is not there says nothing was removed",
    ctl.forget_learning(TEXT) == 0)
ctl._remember_repair("a third phrase", "a third phrase x", "shopping")
left = len(ctl.learned_repairs())
dropped = ctl.forget_learning(None)
chk("and can forget every lesson at once",
    dropped == left and ctl.learned_repairs() == [], (dropped, left))

print("SONGE-LOOP-%s (%d failed)" % ("OK" if not fails else "FAILED",
                                     len(fails)))
sys.exit(1 if fails else 0)
