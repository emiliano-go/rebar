#!/usr/bin/env python3
"""Gates for the frozen abstention/veto organ.

Every gate is a property of the organ as a policy, not a benchmark number:

* it is deterministic and order-insensitive (shuffled evidence votes alike),
* it is inert unless opted in, and never touches an existing abstention,
  an empty answer or a teaching-turn acknowledgement,
* it vetoes on absent subject terms, never on "the archive cannot say",
* an invented calendar year under "how many" is a date, not a count,
* each weighted feature's contribution is exactly weight * value, and
  ablating the decisive weight flips the decision while the others do not,
* an owner's settings never leak into another owner's decision and the
  module keeps no state between calls,
* the tool gate withholds only calls when no provided function fits,
* the module reads no gold label: neither the API nor the source names one.

Run:
  python3 organ/abstain_organ_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ"))

from organ import abstain_organ as O  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


ARCHIVE = {"hamster": True, "luna": True, "birthday": True, "uncle": False}


def archive_has(word):
    return ARCHIVE.get(word)


# ------------------------------------------------------------- opt-in
os.environ.pop(O.ENV, None)
gate("inert without the opt-in", O.enabled() is False)
gate("a decision with the organ off is an allow",
     O.decide_answer("What is the name of my hamster?", "Luna", []).veto is False)
os.environ[O.ENV] = "1"
gate("opt-in enables it", O.enabled() is True)
gate("the opt-in accepts veto as a word",
     O.enabled({O.ENV: "veto"}) and not O.enabled({O.ENV: "0"}))
os.environ.pop(O.ENV, None)

SETTINGS = O.Settings(enabled=True)

# ------------------------------------------------------------- answer veto
allow = O.decide_answer("What is the name of my hamster?", "Luna",
                        ["My hamster is called Luna and she is a Syrian."],
                        archive_has=archive_has, settings=SETTINGS)
gate("a supported answer is allowed", allow.veto is False, allow.trace())

veto = O.decide_answer("What did I bake for my uncle's birthday party?",
                       "lemon cake",
                       ["The cake was lemon and blueberry."],
                       archive_has=archive_has, settings=SETTINGS)
gate("an absent subject vetoes", veto.veto is True, veto.trace())
gate("a veto names the calibrated reason",
     veto.reason == O.REASONS["subject_absent"], veto.reason)

unknown = O.decide_answer("What did I bake for my uncle's birthday party?",
                          "lemon cake", [],
                          archive_has=lambda w: None, settings=SETTINGS)
gate("'cannot say' is never read as absence", unknown.veto is False,
     unknown.trace())

gate("an existing abstention is left alone",
     O.decide_answer("What did I bake?", "", [], settings=SETTINGS).veto is False
     and O.decide_answer("What did I bake?", "x", [], status="abstain",
                         settings=SETTINGS).veto is False)

gate("a teaching-turn acknowledgement is never vetoed",
     O.decide_answer("remember that my hamster is Luna", "Luna", [],
                     archive_has=archive_has, settings=SETTINGS).veto is False)

# ------------------------------------------------------------- shapes
year = O.decide_answer("How many years in total did I spend studying?",
                       "2020", ["In 2020 I studied."], settings=SETTINGS)
gate("a bare year under 'how many' is a date, not a count",
     year.features["year_for_count"] == 1.0, year.features)
carried = O.decide_answer("How many years in total did I spend studying?",
                         "2020", [],
                         settings=O.Settings(enabled=True, threshold=0.25))
gate("...and it can carry a veto when the rule lines up",
     carried.veto is True and carried.features["year_for_count"] == 1.0,
     carried.trace())

# ------------------------------------------------------------- calibration
# Without the archive, absence is graded by how much of the subject is
# missing: one unretrieved term is not proof, a wholly missing subject is.
partial = O.decide_answer("What did I bake for my uncle's birthday party?",
                          "lemon cake", ["My uncle came over."],
                          archive_has=None, settings=SETTINGS)
gate("one missing subject term in evidence alone does not veto",
     partial.veto is False and 0 < partial.features["subject_absent"] < 1,
     partial.trace())
whole = O.decide_answer("What did I bake for my uncle's birthday party?",
                        "lemon cake", ["The cake was lemon and blueberry."],
                        archive_has=None, settings=SETTINGS)
gate("a wholly absent subject in evidence vetoes",
     whole.veto is True
     and whole.features["subject_absent"] == 1.0, whole.trace())

no_number = O.decide_answer("How many fish are in my tank?", "20",
                            ["The tank is blue."], settings=SETTINGS)
gate("a count with no number anywhere in the evidence is flagged",
     no_number.features["agg_no_number"] == 1.0, no_number.trace())
combined = O.decide_answer("How many fish are in my tank?", "20",
                           ["The tank is blue."],
                           settings=O.Settings(enabled=True, threshold=0.5))
gate("...and it carries a veto together with a second feature",
     combined.veto is True
     and combined.reason == O.REASONS["agg_no_number"], combined.trace())
gate("a calendar word is question context, not a subject",
     O.subject_terms("How many museums did I visit in December?") == [],
     O.subject_terms("How many museums did I visit in December?"))
with_number = O.decide_answer("How many fish are in my tank?", "20",
                              ["The tank holds 20 fish."], settings=SETTINGS)
gate("a count the evidence numbers is not flagged",
     with_number.features["agg_no_number"] == 0.0, with_number.trace())
not_count = O.decide_answer("What is the name of my hamster?", "Luna",
                            ["The tank is blue."], settings=SETTINGS)
gate("a non-count question is never flagged as a count",
     not_count.features["agg_no_number"] == 0.0, not_count.trace())

date = O.decide_answer("When did I book the Airbnb?", "book three months early",
                       ["Booking is open."], settings=SETTINGS)
gate("a date question answered with no date is a type mismatch",
     date.features["type_mismatch"] == 1.0, date.features)

num = O.decide_answer("How many fish are in the tank?", "20",
                      ["The tank is blue."], settings=SETTINGS)
gate("a number the evidence never states is a feature",
     num.features["num_unsupported"] == 1.0, num.features)

# ------------------------------------------------------------- determinism
a = O.decide_answer("Which project did I start first, the Ferrari or the Porsche?",
                    'start first, the Ferrari',
                    ["The Porsche was started later."],
                    archive_has=lambda w: w != "porsche", settings=SETTINGS)
b = O.decide_answer("Which project did I start first, the Ferrari or the Porsche?",
                    'start first, the Ferrari',
                    ["The Porsche was started later."],
                    archive_has=lambda w: w != "porsche", settings=SETTINGS)
gate("the same input gives the same decision",
     a.trace() == b.trace(), a.trace())

shuffled = O.decide_answer("How many days did I travel in Hawaii and Seattle?",
                          "4", ["Paris: 4 days.", "Rome: 3 days."],
                          settings=SETTINGS)
shuffled2 = O.decide_answer("How many days did I travel in Hawaii and Seattle?",
                           "4", ["Rome: 3 days.", "Paris: 4 days."],
                           settings=SETTINGS)
gate("evidence order does not change the decision",
     shuffled.trace() == shuffled2.trace())

# masked archive: the evidence is gone, so the subject cannot be attested
masked = O.decide_answer("What is the name of my hamster?", "Luna", [],
                         archive_has=lambda w: False, settings=SETTINGS)
gate("a masked archive vetoes (no evidence left)", masked.veto is True,
     masked.trace())

# ------------------------------------------------------------- ablation
case = dict(question="What did I bake for my uncle's birthday party?",
            answer="lemon cake",
            evidence_texts=["I baked a lemon cake for the birthday party."],
            archive_has=archive_has)
base = O.decide_answer(settings=SETTINGS, **case)
for feature in O.WEIGHTS:
    weights = dict(O.WEIGHTS)
    weights[feature] = 0.0
    ablated = O.decide_answer(
        settings=O.Settings(enabled=True, weights=tuple(sorted(weights.items()))),
        **case)
    if feature == "subject_absent":
        gate("ablating the decisive weight flips the veto",
             base.veto is True and ablated.veto is False, ablated.trace())
    else:
        gate("ablating %s does not flip the veto" % feature,
             ablated.veto == base.veto)

gate("every contribution is weight * feature",
     all(abs(base.contributions[k] - O.WEIGHTS[k] * base.features[k]) < 1e-9
         for k in base.contributions))
gate("the score is the sum of the contributions",
     abs(base.score - sum(base.contributions.values())) < 1e-9)

# ------------------------------------------------------------- threshold
low = O.Settings(enabled=True, threshold=0.99)
gate("a threshold above the score allows", O.decide_answer(
    settings=low, **case).veto is False)
gate("a threshold exactly at the score vetoes", O.decide_answer(
    settings=O.Settings(enabled=True, threshold=base.score), **case).veto
    is True)

# ------------------------------------------------------------- owner isolation
TABLE_A = {"alice": O.Settings(enabled=True, threshold=0.99)}
TABLE_B = {"alice": O.Settings(enabled=True, threshold=0.01)}
alice_a = O.decide_answer(owner="alice", settings=O.settings_for(
    "alice", TABLE_A), **case)
alice_b = O.decide_answer(owner="alice", settings=O.settings_for(
    "alice", TABLE_B), **case)
bob_a = O.decide_answer(owner="bob", settings=O.settings_for(
    "bob", TABLE_A), **case)
gate("two owners' tables decide differently",
     alice_a.veto is False and alice_b.veto is True)
gate("an owner without an entry gets the frozen default",
     bob_a.veto is True and bob_a.trace() == O.decide_answer(
         settings=O.DEFAULT_SETTINGS, **case).trace())
_again = O.decide_answer(owner="alice", settings=O.settings_for(
    "alice", TABLE_A), **case)
gate("call order does not change an owner's decision",
     _again.trace() == alice_a.trace())
gate("the settings tables were not mutated",
     TABLE_A == {"alice": O.Settings(enabled=True, threshold=0.99)}
     and TABLE_B == {"alice": O.Settings(enabled=True, threshold=0.01)})
gate("the module keeps no per-owner state",
     not any(isinstance(v, dict) and "alice" in v
             for v in vars(O).values()))

# ------------------------------------------------------------- no gold
import inspect  # noqa: E402
params = set(inspect.signature(O.decide_answer).parameters)
gate("the answer API takes no gold label",
     not ({"gold", "answer_session_ids", "question_type"} & params), params)
source = inspect.getsource(O)
gate("the source never reads a gold field",
     "answer_session_ids" not in source
     and '["gold"]' not in source and "get(\"gold\")" not in source
     and "gold" not in inspect.getsource(O.decide_answer))

# ------------------------------------------------------------- tool veto
CONVERT = {
    "name": "currency_converter",
    "description": "Convert an amount of money from one currency to another.",
    "parameters": {"type": "object", "properties": {
        "amount": {"type": "number", "description": "the amount to convert"},
        "from_currency": {"type": "string", "description": "source currency"},
        "to_currency": {"type": "string", "description": "target currency"}},
        "required": ["amount", "from_currency", "to_currency"]},
}
good_call = [{"currency_converter": {"amount": 100,
                                     "from_currency": "USD",
                                     "to_currency": "EUR"}}]
no_call = O.decide_tools("Convert 100 USD to EUR", [CONVERT], [], settings=SETTINGS)
gate("no proposed call is not a veto", no_call.veto is False)
good = O.decide_tools("Convert 100 USD to EUR", [CONVERT], good_call,
                      settings=SETTINGS)
bad = O.decide_tools("What is the weather in Paris tomorrow?", [CONVERT],
                     good_call, settings=SETTINGS)
gate("a fitting function keeps its call", good.veto is False, good.trace())
gate("a call no provided function fits is vetoed", bad.veto is True,
     bad.trace())


# ------------------------------------------------------------- consumer wiring
# The consumer is the product boundary: the organ must be able to withhold an
# answer there, and must be bypassed entirely when it is not opted in.
try:
    from organ.consumer import consumer_extract as CE  # noqa: E402
except Exception as exc:  # a deployment without the consumer still gates the organ
    CE = None
    print("SKIP consumer wiring: %s" % exc)

if CE is not None:
    class _Rust:
        def __init__(self, present):
            self.present = present

        def has_terms(self, text):
            return self.present

    span = ("Luna is my hamster.", "s0")
    os.environ[O.ENV] = "1"
    vetoed = CE._abstain_checked("What is the name of my hamster?",
                                {"rust": _Rust(False)},
                                ("answer", "Luna", span))
    gate("the consumer gate vetoes an unsupported answer",
         vetoed[0] == "abstain" and "abstention organ" in str(vetoed[1]),
         vetoed)
    kept = CE._abstain_checked("What is the name of my hamster?",
                               {"rust": _Rust(True)}, ("answer", "Luna", span))
    gate("the consumer gate keeps a supported answer",
         kept[0] == "answer" and kept[1] == "Luna", kept)
    os.environ.pop(O.ENV, None)
    off = CE._abstain_checked("What is the name of my hamster?", {},
                              ("answer", "Luna", span))
    gate("the consumer gate is inert without the opt-in",
         off[0] == "answer" and off[1] == "Luna", off)
    gate("the consumer gate never touches an abstention",
         CE._abstain_checked("q", {}, ("abstain", "no span", None))[0]
         == "abstain")

print()
print("abstain_organ_test: %s" % ("all gates ok" if not fails
                                 else "%d gate(s) failed" % fails))
sys.exit(1 if fails else 0)
