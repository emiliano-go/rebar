#!/usr/bin/env python3
"""Fused-answer policy: the answer is verified against typed fields first.

What must hold before the policy is allowed to change a product answer:

  * the policy's three proven modes are mandatory: an off value or a removal
    is a no-op, and an unknown word only fails to add an optional mode;
  * a question that asks a count/duration gets a refusal when the answer is
    prose, and a zero answer is refused unless a field itself says zero;
  * a unit disagreement (asked hours, answered days) is refused, while a
    bare number is accepted;
  * rendering only drops a unit the question asked for and completes an
    asked head noun - it never changes the value's own words;
  * the policy is deterministic, and its trace is bounded JSON carrying the
    field fingerprint;
  * fields come from the archive's typed ledger and cited span, keep source
    ids, and are verified with the same per-field check as the hop chain.

Run: python3 fused_answer_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ import fused_answer as FA  # noqa: E402
from organ import fused_context as FC  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    if not cond:
        fails += 1


def clear_env():
    os.environ.pop(FA.ENV, None)


# -- the mode switch --------------------------------------------------------
clear_env()
gate("the product default is the gated set",
     FA.modes() == set(FA.DEFAULT_MODES))
for raw, want in ((None, set(FA.DEFAULT_MODES)), ("", set(FA.DEFAULT_MODES)),
                  ("0", set(FA.DEFAULT_MODES)),
                  ("off", set(FA.DEFAULT_MODES)),
                  ("verify", set(FA.DEFAULT_MODES)),
                  ("verify,render", set(FA.DEFAULT_MODES)),
                  ("all", set(FA.MODES)),
                  ("-verify,-render,-trace", set(FA.DEFAULT_MODES)),
                  ("bogus", set(FA.DEFAULT_MODES))):
    if raw is None:
        os.environ.pop(FA.ENV, None)
    else:
        os.environ[FA.ENV] = raw
    gate("switch %r" % (raw,), set(FA.modes()) == want, sorted(FA.modes()))
clear_env()


# -- the shape checks -------------------------------------------------------
gate("prose does not answer a duration",
     FA.type_mismatch("How long was I in Korea for?", "North and South"))
gate("prose does not answer a count",
     FA.type_mismatch("How many autographed footballs?", "**Marketplaces**"))
gate("a number answers a count",
     not FA.type_mismatch("How many films?", "five"))
gate("money answers how much",
     not FA.type_mismatch("How much did I spend?", "$60"))
gate("money answers how much even when the shape is read as a count",
     not FA.type_mismatch("How much have I made selling eggs?", "$120"))
gate("money still does not answer how many",
     FA.type_mismatch("How many eggs did I sell?", "$120"))
gate("a date answers when",
     not FA.type_mismatch("When did I move?", "2023-04-10"))
gate("hours vs days is a unit disagreement",
     FA.unit_mismatch("How many hours did I drive?", "0.62 days") ==
     ("hour", "day"))
gate("an alias is the same unit",
     FA.unit_mismatch("How many minutes did I wait?", "12 mins") == ())
gate("the asked unit inside a compound answer agrees",
     FA.unit_mismatch("How many hours did I drive?", "2 hours 30 minutes") ==
     ())
gate("a bare number has no unit to disagree",
     FA.unit_mismatch("How many hours did I drive?", "15") == ())
gate("a zero is unsupported with no zero field",
     FA.zero_unsupported("0 days", FC.FusedContext(query="q")))
zero_ctx = FC.FusedContext(query="q", fields=(FC.FusedField(
    name="days", value="0 days", kind="record", source_id="ledger:0"),))
gate("a zero field supports a zero answer",
     not FA.zero_unsupported("0 days", zero_ctx))


# -- rendering --------------------------------------------------------------
gate("safe render keeps the unit",
     FA.render("How many months before my anniversary?", "2 months") ==
     "2 months")
gate("canon drops an asked unit",
     FA.canonicalize("How many months before my anniversary?",
                     "2 months") == "2")
gate("canon keeps an unasked unit",
     FA.canonicalize("How many months before my anniversary?",
                     "2 weeks") == "2 weeks")
gate("canon converts an exactly convertible time unit",
     FA.canonicalize("How many hours did I drive?", "0.62 days") ==
     "15 hours")
gate("canon does not convert a calendar unit",
     FA.canonicalize("How many days is that?", "2 months") == "2 months")
gate("an asked head noun completes the answer",
     FA.render("What type of rice is my favorite?",
               "Japanese short-grain") == "Japanese short-grain rice")
gate("head-noun completion needs grounding when evidence is given",
     FA.render("What type of rice is my favorite?", "Japanese short-grain",
               evidence="I like Japanese short-grain rice.") ==
     "Japanese short-grain rice"
     and FA.render("What type of rice is my favorite?", "Japanese short-grain",
                   evidence="I like basmati.") == "Japanese short-grain")
gate("an answer that already ends in the asked head noun is not extended",
     FA.render("What type of camera lens did I buy?", "70-200mm zoom lens",
               evidence="I bought a 70-200mm zoom lens for the camera.") ==
     "70-200mm zoom lens")
gate("page furniture is removed",
     FA.render("What did I say?",
               "## 04 User (2023/04/10) yeah, the GPS") == "yeah, the GPS")


# -- the policy -------------------------------------------------------------
clear_env()
gate("unset means the default is on", FA.enabled())
os.environ[FA.ENV] = "0"
d = FA.decide("How long was I in Korea for?", "answer", "North and South")
gate("off cannot disable the policy", d.status == "abstain"
     and "not a duration" in d.reason, d.reason)

os.environ[FA.ENV] = "verify,render,canon,trace"
d = FA.decide("How long was I in Korea for?", "answer", "North and South")
gate("verify refuses the prose duration", d.status == "abstain"
     and "not a duration" in d.reason, d.reason)
d2 = FA.decide("How many months before my anniversary?", "answer", "2 months")
gate("render keeps the grounded number", (d2.status, d2.value) ==
     ("answer", "2"), (d2.status, d2.value))
gate("the trace is bounded JSON with a fingerprint",
     isinstance(d2.trace, dict) and d2.trace.get("fingerprint")
     and len(json.dumps(d2.trace)) < 4000, d2.trace.get("fingerprint"))
again = FA.decide("How many months before my anniversary?", "answer",
                  "2 months")
gate("the policy is deterministic", again.trace == d2.trace)
d3 = FA.decide("What is my favorite color?", "answer", "blue")
gate("a supported short answer is untouched", (d3.status, d3.value) ==
     ("answer", "blue"))
os.environ[FA.ENV] = "verify"
d4 = FA.decide("How many hours did I drive?", "answer", "0.62 days")
gate("verify converts an exactly convertible unit instead of refusing",
     (d4.status, d4.value) == ("answer", "15 hours"), (d4.status, d4.value))
d5 = FA.decide("How many hours did I drive?", "answer", "2 months")
gate("verify still refuses a unit it cannot convert",
     d5.status == "abstain", (d5.status, d5.reason))
clear_env()


# -- fields from the typed ledger and the cited span ------------------------
from organ.consumer.ledger import LedgerIndex  # noqa: E402

led = LedgerIndex()
led.add_documents([("d1",
                    "## User (2023/04/10)\n\n"
                    "I have five issues of National Geographic finished.\n"
                    "My favorite color is blue.\n")])
docs = {"ctx": {"ledger": led.to_dict()},
        "doc": b"## User (2023/04/10)\n\nI have five issues finished.\n"}
os.environ[FA.ENV] = "verify,trace"
ctx = FA.fields_for("how many issues did I finish", docs=docs,
                    span_text="I have five issues finished.")
gate("fields are built from the ledger", any(
    f.source_id.startswith("ledger:") for f in ctx.fields),
    [f.source_id for f in ctx.fields][:3])
gate("the cited span is a field", any(
    f.source_id == "span:cited" for f in ctx.fields))
gate("every field is verified", len(ctx.verification) == len(ctx.fields))
gate("the context is bounded", len(ctx.fields) <= 12)
gate("the same docs produce the same fingerprint",
     ctx.fingerprint() == FA.fields_for(
         "how many issues did I finish", docs=docs,
         span_text="I have five issues finished.").fingerprint())
before = json.dumps(docs["ctx"], sort_keys=True)
FA.fields_for("how many issues did I finish", docs=docs,
              span_text="I have five issues finished.")
gate("the policy does not mutate the archive context",
     json.dumps(docs["ctx"], sort_keys=True) == before)

# -- owner isolation --------------------------------------------------------
led2 = LedgerIndex()
led2.add_documents([("d1", "I have five issues of the magazine finished.")])
for entry in led2.entries:
    entry["owner"] = "someone-else"
docs2 = {"ctx": {"ledger": led2.to_dict()}}
ctx2 = FA.fields_for("how many issues did I finish", docs=docs2, user="me")
gate("another owner's ledger row is dropped",
     not any(f.source_id.startswith("ledger:") for f in ctx2.fields),
     [f.source_id for f in ctx2.fields][:3])
ctx3 = FA.fields_for("how many issues did I finish", docs=docs2, user="someone-else")
gate("the owner's own ledger row is kept",
     any(f.source_id.startswith("ledger:") for f in ctx3.fields),
     [f.source_id for f in ctx3.fields][:3])
ctx4 = FA.fields_for("how many issues did I finish", docs=docs2, user=None)
gate("an unnamed user gets no owned ledger row",
     not any(f.source_id.startswith("ledger:") for f in ctx4.fields),
     [f.source_id for f in ctx4.fields][:3])

# -- preference-safe --------------------------------------------------------
os.environ[FA.ENV] = "verify,render,trace"
dp = FA.decide("What do I prefer for breakfast?", "answer", "North and South")
gate("a preference answer is never refused",
     (dp.status, dp.value) == ("answer", "North and South"),
     (dp.status, dp.value))
gate("a preference question is recognized", FA.preference_intent(
    "What's my favorite kind of rice?"))
gate("a count question is not a preference",
     not FA.preference_intent("How many films did I watch?"))
clear_env()


# -- shape: safe surface fixing from the cited span ------------------------
os.environ[FA.ENV] = "shape"
gate("shape trims a dangling function-word tail",
     FA.shape("how far", "70-200mm zoom lens at a") == "70-200mm zoom lens",
     FA.shape("how far", "70-200mm zoom lens at a"))
gate("shape keeps a complete phrase",
     FA.shape("where", "at home") == "at home",
     FA.shape("where", "at home"))
gate("shape reattaches a token cut at the hyphen",
     FA.shape("what truck", "Ford F",
              "I drive a Ford F-150 pickup truck.") == "Ford F-150",
     FA.shape("what truck", "Ford F",
              "I drive a Ford F-150 pickup truck."))
gate("shape never invents a continuation",
     FA.shape("what truck", "Ford F", "The F was a letter.") == "Ford F",
     FA.shape("what truck", "Ford F", "The F was a letter."))
gate("shape leaves a complete token alone",
     FA.shape("what lens", "70-200mm",
              "the 70-200mm lens") == "70-200mm",
     FA.shape("what lens", "70-200mm", "the 70-200mm lens"))
d = FA.decide("What truck do I drive?", "answer", "Ford F",
              span_text="I drive a Ford F-150 pickup truck.")
gate("decide applies shape when the mode is on",
     d.status == "answer" and d.value == "Ford F-150", d)
clear_env()

print("FUSED-ANSWER-%s (%d failed)" % ("OK" if not fails else "FAILED", fails))
sys.exit(1 if fails else 0)
