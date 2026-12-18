"""Elaboration follow-up intent: recognise, bind, and never search.

The failure this pins down: after an answer, "give me a more in depth
explanation" / "give me an example" / "simplify" / "eli5" were not a
follow-up at all - each fell into a different wrong lane, and the phrase
itself could leave for the web as a query.

Gates:
  1. recognition - the five live phrasings map to the right kind, and the
     stubbed web lookup is never called for them;
  2. near misses - a real question that merely contains the words keeps its
     own pipeline (no elaboration, no hijack);
  3. binding - depth/simplify/example compose from the previous turn's
     cited material (same docs source), never from a new search;
  4. honesty - when the cited material cannot support the request, one
     plain line says so instead of an invented answer;
  5. the artifact - the phrase banks live in core_py/offer_vocabulary.json,
     proven by editing a copy and watching the intent follow.

Run with the venv python. Exit 0 iff every gate is green.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

os.environ["REBAR_TOTEM"] = "0"
TMP = tempfile.mkdtemp(prefix="rebar_elab_test_")
os.environ["REBAR_DATA_ROOT"] = TMP

try:
    from core_py import elaboration
except Exception as exc:                       # the module is the change
    print("FAIL elaboration module: %s" % exc)
    sys.exit(1)

import rebar_api                               # noqa: E402
import rebartools.tool_ctl as tool_ctl          # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %-56s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


# ---------- the controller, with a stubbed web lookup -------------------
web_calls = []


def stub_web(*args, **kwargs):
    web_calls.append(args)
    return {"status": "abstain", "reason": "no_tool",
            "detail": "stubbed lookup - no network in this suite"}


ctl = tool_ctl.ToolCtl(user="elab", data=TMP)
ctl._web_lookup = stub_web

ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")
DOCS = bool(ORGAN and os.path.isfile(ORGAN))
if DOCS:
    os.environ["REBAR_ORGAN_RS_BIN"] = ORGAN

FOLDER = os.path.join(TMP, "docs")
os.makedirs(FOLDER, exist_ok=True)
with open(os.path.join(FOLDER, "glossary.md"), "w", encoding="utf-8") as fh:
    fh.write(
        "### Q13: the deploy flow\n\n"
        "Q13 controls the deploy flow. The release pipeline freezes the "
        "branch, then builds the bundle. Finally it writes the bundle to the "
        "artifact store, and every step is logged to the audit trail. For "
        "example, a failed build writes a red row to the ledger.\n\n"
        "### Q7: the quarterly review\n\n"
        "The quarterly review plans the budget. The owner of the review is "
        "Sarah.\n")


def say(text):
    return ctl.handle(text)


# ---------- 1. the five live phrasings --------------------------------
LIVE = [
    ("give me a more in depth explanation", "depth"),
    ("give me a more detailed explanation", "depth"),
    ("give me an example", "example"),
    ("give me an easier explanation", "simplify"),
    ("eli5", "simplify"),
]
for phrase, want in LIVE:
    got = elaboration.classify(phrase)
    gate("recognise %r as %s" % (phrase, want), got == want, "got %r" % got)

if DOCS:
    ing = say("read the documents in %s" % FOLDER)
    gate("archive ingests", ing.get("status") == "done",
         json.dumps(ing)[:120])
    base = say("what is Q13")
    gate("definition answered and cited",
         base.get("status") == "done" and base.get("source"),
         json.dumps(base)[:160])
    before_web = len(web_calls)
    for phrase, want in LIVE:
        r = say(phrase)
        gate("live %r answers as %s" % (phrase, want),
             r.get("elaboration") == want
             and r.get("status") in ("done", "smalltalk"),
             json.dumps(r)[:160])
    gate("no live phrasing became a web query",
         len(web_calls) == before_web, "web calls: %d" % len(web_calls))
else:
    print("SKIP docs-backed live phrasings (no rebar-organ binary)")

# ---------- 2. near misses keep their own pipeline ------------------
NEAR = [
    "explain how to add a meeting",
    "give me an example of a shopping list",
    "simplify my expenses",
    "tell me more about the warranty",
    "explain the deploy flow in simple terms",
]
for phrase in NEAR:
    gate("near miss not recognised: %r" % phrase,
         elaboration.classify(phrase) is None
         and ctl._elaboration_turn(phrase) is None)

# a near miss that names records still reaches the record tool
say("i spent 25 dollars on lunch")
r = say("simplify my expenses")
gate("'simplify my expenses' still reaches expenses",
     r.get("elaboration") is None and r.get("tool") == "expenses",
     json.dumps(r)[:160])

# ---------- 3. binding to the previous turn --------------------------
if DOCS:
    say("what is Q13")
    d = say("give me a more in depth explanation")
    gate("depth expands the same cited source",
         d.get("elaboration") == "depth" and d.get("source") == base.get("source")
         and len(str(d.get("value"))) > len(str(base.get("value")))
         and "Finally" in str(d.get("value")), json.dumps(d)[:200])
    s = say("give me an easier explanation")
    gate("simplify shortens the same cited source",
         s.get("elaboration") == "simplify" and s.get("source") == base.get("source")
         and len(str(s.get("value"))) < len(str(d.get("value"))),
         json.dumps(s)[:200])
    ex = say("give me an example")
    gate("example is quoted from the cited source",
         ex.get("elaboration") == "example" and ex.get("source") == base.get("source")
         and "For example" in str(ex.get("value")), json.dumps(ex)[:200])
    gate("no composition searched the web",
         len(web_calls) == 0, "web calls: %d" % len(web_calls))
else:
    print("SKIP binding gates (no rebar-organ binary)")

# ---------- 4. honest refusals --------------------------------------
fresh = tool_ctl.ToolCtl(user="elab2", data=TMP)
fresh._web_lookup = stub_web
r = fresh._elaboration_turn("give me an example")
gate("nothing answered yet -> honest no-context line",
     r.get("status") == "smalltalk"
     and any(k in (r.get("reply") or "").lower()
             for k in ("nothing to elaborate", "no answer",
                       "nothing has been answered")),
     json.dumps(r)[:160])

if DOCS:
    say("what is Q7")
    r = say("give me an example")
    gate("no example in the source -> says so",
         r.get("elaboration") == "example"
         and "no example" in (r.get("value") or "").lower(),
         json.dumps(r)[:160])
    r = say("give me an easier explanation")
    gate("already plain -> says so instead of inventing",
         r.get("elaboration") == "simplify"
         and ("no plainer" in (r.get("value") or "").lower()
              or "as plain" in (r.get("value") or "").lower()),
         json.dumps(r)[:160])
else:
    print("SKIP honest-refusal docs gates (no rebar-organ binary)")

# ---------- 5. the phrases live in the artifact -----------------------
with open(os.path.join(ROOT, "core_py", "offer_vocabulary.json"),
          encoding="utf-8") as fh:
    artifact = json.load(fh)
edited = json.loads(json.dumps(artifact))
edited["elaboration"]["abbreviations"] = ["explain it to a child"]
vocab_path = os.path.join(TMP, "offer_vocabulary.json")
with open(vocab_path, "w", encoding="utf-8") as fh:
    json.dump(edited, fh)
os.environ["REBAR_ELABORATION_VOCAB"] = vocab_path
elaboration.reset_cache()
try:
    gate("a phrase added to the artifact is recognised",
         elaboration.classify("explain it to a child") == "simplify")
    gate("a phrase removed from the artifact is no longer recognised",
         elaboration.classify("eli5") is None)
finally:
    os.environ.pop("REBAR_ELABORATION_VOCAB", None)
    elaboration.reset_cache()
gate("the shipped artifact still recognises eli5",
     elaboration.classify("eli5") == "simplify")

shutil.rmtree(TMP, ignore_errors=True)
print("ELABORATION-INTENT-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
