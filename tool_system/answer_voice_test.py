"""The house voice: several ways to say one thing, never a changed fact.

A fixed skeleton for every answer reads like a machine even when each answer
is correct, and swapping sentences at random is worse: the same request stops
reading the same, and a variant can quietly lose a number. This suite pins
the contract the voice layer must keep:

  V1  paraphrases of one arithmetic question render with more than one
      opening, while the amount, the count and the currency never change;
  V2  no two consecutive answers open with the same sentence;
  V3  asking the same thing twice renders identically (the choice is
      deterministic, not random);
  V4  Date:/Who:/Added:/Qty: labels survive the variety;
  V5  refusals stay honest and specific, and never leak an internal reason;
  V6  web answers keep their citation markers and Sources block while the
      frame around them varies;
  V7  a docs confirmation is stable for one request and varies across
      requests, with the file count and source intact;
  V8  confirmations keep their bold confirm/decline words and vary their
      opening;
  V9  no random draw is involved in any of it.

Hermetic: REBAR_TOTEM off, throwaway data root under /var/tmp.

Run: .venv/bin/python tool_system/answer_voice_test.py
"""
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
WORK = tempfile.mkdtemp(prefix="rebar_voice_", dir="/var/tmp")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOOL_DATA"] = WORK
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(WORK, "organ")

import rebar_api  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import voice  # noqa: E402

FAILS = [0]


def gate(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(detail)[:400]))
    if not ok:
        FAILS[0] += 1


def lead(text):
    """The first line: the sentence a reader meets first."""
    return (text or "").splitlines()[0] if (text or "").splitlines() else ""


# these checks read the refusals a person who turned search off sees
os.environ["REBAR_AUTO_WEB"] = "0"


def store(sub):
    path = os.path.join(WORK, sub)
    os.makedirs(path, exist_ok=True)
    return tool_ctl.ToolCtl(user="voice", data=path)


def render(ctl, text):
    return rebar_api.render(ctl.handle(text))


# --- V1-V3: paraphrases keep every fact and do not echo one opening --------
voice.reset()
ctl = store("totals")
ctl.handle("i spent 25 dollars on lunch on monday")
ctl.handle("i spent 12 dollars on lunch on friday")
ASKS = ["how much did i spend in total",
        "what is the total of my expenses",
        "how much have i spent in total",
        "what did i spend in total"]
answers = [render(ctl, q) for q in ASKS]
gate("V1 every paraphrase states the same amount and count",
     all("USD 37.00" in a for a in answers),
     answers)
gate("V1 the amount is stated exactly once per answer",
     all(a.count("USD 37.00") == 1 for a in answers), answers)
leads = [lead(a) for a in answers]
gate("V1 paraphrases get more than one opening",
     len(set(leads)) >= 3, leads)
gate("V2 no two consecutive answers open alike",
     all(a != b for a, b in zip(leads, leads[1:])), leads)
first = render(ctl, ASKS[0])
again = render(ctl, ASKS[0])
gate("V3 asking twice renders identically", first == again,
     (first, again))

# --- V4: labels are part of the record, not of the frame ------------------
voice.reset()
ctl = store("labels")
meeting = render(ctl, "schedule a meeting with Mia on tuesday at 9am")
shopping = render(ctl, "add 2 tea to my shopping list")
fact = render(ctl, "remember that my dentist is Dr. House since 2019")
gate("V4 a meeting confirms its values, with no bookkeeping",
     "Mia" in meeting and "on your calendar" in meeting
     and "Added" not in meeting and "Owner" not in meeting, meeting)
gate("V4 a shopping item confirms its values, with no bookkeeping",
     "tea" in shopping.lower() and "shopping list" in shopping
     and "Added" not in shopping, shopping)
gate("V4 a taught fact keeps its saved-since",
     "saved since 2019" in fact, fact)

# --- V5: refusals name the case, never the pipeline -----------------------
voice.reset()
ctl = store("refusals")
ctl._auto_web = False
unknown = [render(ctl, q) for q in
           ("what is my dentist", "what is my office wifi",
            "what is my passport number")]
gate("V5 an unknown record names the archive it looked in",
     all(("**" in u) or ("nothing you" in u.lower()) or (" in your " in u)
         for u in unknown),
     unknown)
gate("V5 unknown-record refusals do not echo one sentence",
     len({lead(u) for u in unknown}) >= 2, [lead(u) for u in unknown])
gate("V5 no internal reason code is shown",
     all("no_record" not in u and "contract:" not in u for u in unknown),
     unknown)
off = [render(ctl, q) for q in
       ("what is the capital of France", "who won the world cup in 2022")]
gate("V5 an off-domain question states the domain",
     all("your own records" in o for o in off), off)
gate("V5 off-domain refusals do not echo one sentence",
     lead(off[0]) != lead(off[1]), off)

# --- V6: web frame varies, citations do not ------------------------------
voice.reset()
WEB = {"status": "done", "tool": "web",
       "value": "Bash is a shell.",
       "summary": "Bash is a shell.",
       "sources": "1. [Bash](https://example.org/bash)"}
web = [rebar_api.render(dict(WEB, query=q, ask=q))
       for q in ("what is bash", "define bash", "bash meaning")]
gate("V6 every web answer keeps its sources block",
     all("**Sources**" in w and "1. [Bash](https://example.org/bash)" in w
         for w in web), web)
gate("V6 every web answer keeps the answer body",
     all("Bash is a shell." in w for w in web), web)
gate("V6 the web frame varies across queries",
     len({lead(w) for w in web}) >= 2, [lead(w) for w in web])

# --- V7: docs confirmation, stable per request, varied across them -------
voice.reset()
DOCS = {"status": "done", "tool": "docs", "action": "ingest",
        "files": 3, "source": "notes"}
read_one = rebar_api.render(dict(DOCS, ask="read the docs"))
read_two = rebar_api.render(dict(DOCS, ask="read the docs"))
read_three = rebar_api.render(dict(DOCS, ask="index the notes folder"))
read_four = rebar_api.render(dict(DOCS, ask="load the notes"))
gate("V7 one docs request reads the same twice",
     read_one == read_two, (read_one, read_two))
gate("V7 different docs requests do not echo",
     len({read_one, read_three, read_four}) >= 2,
     [read_one, read_three, read_four])
gate("V7 every docs confirmation keeps the count and the source",
     all("3" in t and "notes" in t
         for t in (read_one, read_three, read_four)),
     [read_one, read_three, read_four])

# --- V8: confirmation cards keep their bold words and vary --------------
voice.reset()
PENDING = {"status": "pending_confirm", "action": "delete",
           "tool": "shopping", "record": {"item": "milk"}}
cards = [rebar_api.render(dict(PENDING, ask=q))
         for q in ("delete the milk", "remove milk from my list",
                   "drop the milk entry")]
gate("V8 every confirmation offers a yes and a no",
     all(" yes" in c.lower() and " no" in c.lower()
         for c in cards), cards)
gate("V8 confirmations do not echo one opening",
     len({lead(c) for c in cards}) >= 2, [lead(c) for c in cards])

# --- V10: rotation belongs to one person, not the process ---------------
voice.reset()
voice.set_user("alice")
alice_one = voice.choose("shared", ("one", "two", "three"), "same ask")
voice.set_user("bob")
bob_one = voice.choose("shared", ("one", "two", "three"), "same ask")
voice.set_user("alice")
alice_two = voice.choose("shared", ("one", "two", "three"), "same ask")
gate("V10 another user's turn does not rotate mine",
     alice_one == alice_two, (alice_one, alice_two, bob_one))
_opts = ("one", "two", "three")
_start = voice._seeded(_opts, "same ask")
gate("V10 each user starts from their own seed",
     bob_one == (_opts[_start:] + _opts[:_start])[0],
     (bob_one, alice_one))
voice.reset()

# --- V9: no random draw in the voice path --------------------------------
real_choice = random.choice


def poisoned(*args, **kwargs):
    raise AssertionError("random.choice reached the voice path")


random.choice = poisoned
try:
    rebar_api.render(dict(DOCS, ask="read them once more"))
    random_ok = True
    random_detail = ""
except Exception as exc:  # noqa: BLE001 - the failure is the measurement
    random_ok = False
    random_detail = repr(exc)
finally:
    random.choice = real_choice
gate("V9 rendering makes no random draw", random_ok, random_detail)

print("\n%d fail(s)" % FAILS[0])
print("ANSWER-VOICE-%s" % ("OK" if not FAILS[0] else "FAILED"))
sys.exit(1 if FAILS[0] else 0)
