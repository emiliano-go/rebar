#!/usr/bin/env python3
"""Gates for answer_select: candidate kinds, weakness, and the date gate.

No archive, no organ, no benchmark: Candidate values stand in for the
mechanisms.  The contract is that selection is conservative - a candidate
replaces the answer only when it is newer than the answer's own evidence or
the answer is not answer-shaped - and that a shadow collection changes
nothing.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

_saved_profile = os.environ.get("REBAR_POLICY_PROFILE")
os.environ["REBAR_POLICY_PROFILE"] = "benchmark"
from organ.consumer import answer_select as AS  # noqa: E402
if _saved_profile is None:
    os.environ.pop("REBAR_POLICY_PROFILE", None)
else:
    os.environ["REBAR_POLICY_PROFILE"] = _saved_profile

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def env(**kw):
    saved = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return saved


def restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_mode():
    saved = env(REBAR_ANSWER_ARB=None)
    gate("unset is on (the organ is enabled)",
         AS.mode() == "on" and AS.enabled())
    os.environ["REBAR_ANSWER_ARB"] = "off"
    gate("off disables the organ", AS.mode() == "off" and not AS.enabled())
    os.environ["REBAR_ANSWER_ARB"] = "shadow"
    gate("shadow is enabled but not on", AS.enabled() and AS.mode() == "shadow")
    os.environ["REBAR_ANSWER_ARB"] = "nonsense"
    gate("an unknown mode falls back to on", AS.mode() == "on")
    restore(saved)


def test_kinds():
    gate("a count question asks for a count",
         AS.asked_kind("How many doctors did I visit?") == "count")
    gate("a when question asks for a date",
         AS.asked_kind("When did I move?") == "date")
    gate("a duration question asks for a duration",
         AS.asked_kind("How long was the trip?") == "duration")
    gate("money is a kind", AS.kind_of("$1,250") == "money")
    gate("a date is a kind", AS.kind_of("2023-05-30") == "date")
    gate("a word-number duration is a duration",
         AS.kind_of("nine months") == "duration"
         and AS.kind_of("96 days") == "duration")
    gate("a passage is a kind", AS.kind_of(" ".join(["word"] * 20)) == "passage")
    gate("how often asks for a frequency",
         AS.asked_kind("How often do I see my therapist?") == "frequency")
    gate("a recurrence phrase is a frequency kind",
         AS.kind_of("every week") == "frequency"
         and AS.kind_of("twice a month") == "frequency")


def test_weak():
    gate("empty is weak", AS.weak("", "How many?"))
    gate("meta furniture is weak", AS.weak("Here's what I'd focus on: x",
                                           "How many?"))
    gate("a passage is weak when a count was asked",
         AS.weak(" ".join(["word"] * 20), "How many?"))
    gate("a number is not weak", not AS.weak("5", "How many?"))
    gate("a short entity is not weak", not AS.weak("Denver", "Where do I live?"))


def cand(source, value, **detail):
    return AS.Candidate(source, value, detail)


def test_choose():
    gate("nothing to choose keeps the answer", AS.choose("q?", []) is None)
    primary = cand("primary", "124", date="2023-05-25")
    state = cand("state", "132", date="2023-05-30", score=2.5)
    got = AS.choose("What is my highest score?", [primary, state])
    gate("a later state replaces the older value",
         got is state, got.as_dict() if got else None)
    early = cand("state", "99", date="2023-01-01")
    gate("an earlier state does not replace the answer",
         AS.choose("What is my highest score?", [primary, early]) is None)
    bare = cand("state", "99", date="2023-05-30", score=0.3)
    gate("a bare later number does not overrule a non-empty answer",
         AS.choose("What is my highest score?", [primary, bare]) is None)
    months = cand("primary", "nine months", date="2023-09-01")
    less_specific = cand("state", "nine", date="2023-10-01", score=3.0)
    gate("a less answer-shaped later state does not replace a duration",
         AS.choose("How long have my parents been staying with me?",
                   [months, less_specific]) is None)
    empty = cand("primary", "")
    gate("an empty primary is filled by a strong candidate",
         AS.choose("What is my highest score?", [empty, state]) is state)
    syn = cand("synthesis", "15 hours", derived=True)
    passage = cand("primary", " ".join(["word"] * 20))
    got = AS.choose("How many hours in total?", [passage, syn])
    gate("a weak passage loses to a typed candidate", got is syn)


def test_collect():
    got = AS.collect("How many?", {}, [], primary="5")
    gate("collect keeps the primary first",
         len(got) == 1 and got[0].source == "primary" and got[0].value == "5",
         [c.as_dict() for c in got])
    got = AS.collect("How many?", {}, [], primary="5",
                     primary_detail={"date": "2023-05-25"})
    gate("the primary's date travels with it",
         got[0].detail.get("date") == "2023-05-25", got[0].as_dict())


def test_refine_arbitrate():
    gate("a date question keeps only the date",
         AS.refine("When did it happen?",
                   "it happened on 2023-05-30 in Denver") == "2023-05-30",
         AS.refine("When did it happen?", "it happened on 2023-05-30 in Denver"))
    gate("a count question keeps only the number",
         AS.refine("How many people?", "there were 12 people") == "12")
    gate("a leading possessive is not part of the answer",
         AS.refine("What are A, B and C?", "Its counties") == "counties")
    gate("a passage is cut to its first clause",
         len(AS.refine("What is X?", "X is a thing which does Y; it also does Z").split()) < 12)
    date = cand("state", "2023-05-30")
    name = cand("primary", "Denver")
    gate("a date candidate matches a date question",
         AS.type_score("When?", date) > AS.type_score("When?", name))
    gate("arbitration prefers the asked type",
         AS.arbitrate("When did it happen?", [name, date]) is date)
    gate("a wrong-kind primary is replaced by the asked type",
         AS.choose("When did it happen?", [name, date]) is date)
    gate("a same-kind alternative does not displace the primary",
         AS.choose("When did it happen?",
                   [cand("primary", "2023-01-01"), date]) is None)


def test_answer_shape_patterns():
    where = "Where did I redeem a $5 coupon on coffee creamer?"
    issue = "What was the first issue I had with my new car after its first service?"
    play = "What play did I attend at the local community theater?"
    rotation = ("I'm checking our previous chat about the shift rotation sheet "
                "for GM social media agents. Can you remind me what the "
                "rotation for Admon on a Sunday?")
    last = "What is my last name?"
    gate("a where question asks for a place",
         AS.asked_kind(where) == "place", AS.asked_kind(where))
    gate("a price fragment is weak for a place question",
         AS.weak("$5", where))
    gate("a price cannot answer a place question",
         not AS.shape_ok(where, "$5") and AS.shape_ok(where, "Target"))
    gate("a spoken fragment is weak",
         AS.weak("yeah, the GPS", issue))
    gate("a play question asks for a name",
         AS.asked_kind(play) == "name", AS.asked_kind(play))
    gate("a title answers a name question",
         not AS.weak("The Glass Menagerie", play)
         and AS.shape_ok(play, "The Glass Menagerie"))
    gate("a question echo is weak",
         AS.weak("Admon", rotation) and AS.echo(rotation, "Admon"))
    gate("a descriptive phrase is weak where a name was asked",
         AS.weak("accurate and up-to-date", last))
    gate("a lowercase single name is not weak",
         not AS.weak("emily", play))
    gate("a typed value quoted by the question is not an echo",
         not AS.echo("How many of the 5 people came?", "5"))
    # A wrong-shaped primary is replaced when the asked kind is available.
    place = cand("state", "Target", score=2.5)
    gate("a listed place replaces a price primary",
         AS.choose(where, [cand("primary", "$5"), place]) is place)
    answer = cand("ledger", "GPS system not functioning correctly")
    gate("a full phrase replaces a spoken fragment",
         AS.choose(issue, [cand("primary", "yeah, the GPS"), answer])
         is answer)
    choice_q = ("Which vehicle did I take care of first in February, "
                "the bike or the car?")
    gate("a choice answer repeats an option and is not an echo",
         not AS.echo(choice_q, "bike")
         and not AS.weak("bike", choice_q))
    weak_hint = cand("rust", "39", confidence=0.5)
    messy = cand("primary", "Photo (take a clear, well-lit photo)")
    gate("a low-confidence hint does not replace a weak primary",
         AS.choose("How many pieces of jewelry did I acquire?",
                   [messy, weak_hint]) is None)


def test_select_refuses_wrong_shape():
    from organ.consumer import consumer_extract as E
    saved = env(REBAR_ANSWER_ARB="off", REBAR_QA_GATE="strict")
    ctx = {"_answer_turns": [{"text": "I redeemed a $5 coupon at Target.",
                              "file": "s0.md", "speaker": "user",
                              "date": "2023-05-27"}]}
    result = ("answer", "$5", None)
    q = "Where did I redeem a $5 coupon on coffee creamer?"
    got = E._select(q, ctx, result)
    gate("off keeps the old answer untouched", got == result, got)
    os.environ["REBAR_ANSWER_ARB"] = "on"
    ctx = {"_answer_turns": [{"text": "I redeemed a $5 coupon at Target.",
                              "file": "s0.md", "speaker": "user",
                              "date": "2023-05-27"}]}
    got = E._select(q, ctx, result)
    gate("on refuses a primary whose shape cannot answer the question",
         got[0] == "abstain" and "shape" in str(got[1]), got)
    ctx = {"_answer_turns": [{"text": "I redeemed a $5 coupon at Target.",
                              "file": "s0.md", "speaker": "user",
                              "date": "2023-05-27"}]}
    got = E._select(q, ctx, ("answer", "Target", None))
    gate("on keeps a primary of the asked kind", got == ("answer", "Target", None),
         got)
    restore(saved)


def test_state_gating():
    choice = "Which seeds were started first, the tomatoes or the marigolds?"
    got = AS.choose(choice, [
        cand("primary", "tomatoes", date="2023-03-10"),
        cand("state", "March", date="2023-03-10", score=3.2,
             intent="current", cued=True)])
    gate("a state mention does not override a choice option", got is None, got)
    total = ("How much total money have I spent on bike-related expenses "
             "since the start of the year?")
    got = AS.choose(total, [
        cand("primary", "$185", date="2023-05-05"),
        cand("state", "$40", date="2023-05-05", score=2.8,
             intent="current", cued=True)])
    gate("a state mention does not override a total sum", got is None, got)
    got = AS.choose("How much did I spend on gifts for my sister?", [
        cand("primary", "$300", date="2023-05-21"),
        cand("state", "$200", date="2023-05-21", score=3.0,
             intent="current", cued=True)])
    gate("a state mention does not override a spend question", got is None, got)
    state = cand("state", "six", date="2023-05-24", score=3.6,
                 intent="current", cued=False)
    got = AS.choose("How many times have I worn my new sneakers?",
                    [cand("primary", "four", date="2023-05-24"), state])
    gate("an exact-kind same-day state still updates a count",
         got is state, got.as_dict() if got else None)
    state = cand("state", "7", date="2023-08-11", score=4.1,
                 intent="previous", cued=False)
    got = AS.choose("How many bass did I catch on the earlier fishing trip?",
                    [cand("primary", "2", date="2023-06-01"), state])
    gate("an exact-kind previous state updates an earlier-trip count",
         got is state, got.as_dict() if got else None)
    gate("continuation fragments are weak",
         AS.weak("It's always exciting to see", "What song?")
         and AS.weak("Wow", "What dance?"))
    gate("a company question asks for a name",
         AS.asked_kind("remind me of the company you mentioned") == "name")
    gate("a bare month or weekday is a date",
         AS.kind_of("April") == "date" and AS.kind_of("Friday") == "date")
    gate("frequency is a kind",
         AS.asked_kind("How often do I see my therapist?") == "frequency"
         and AS.kind_of("every week") == "frequency")


def test_gate():
    saved = env(REBAR_QA_GATE=None)
    gate("the gate defaults to shadow",
         AS.gate_mode() == "shadow", AS.gate_mode())
    hi = AS.answer_confidence(1.0, 80.0)
    lo = AS.answer_confidence(0.3, 10.0)
    gate("full support over a strong sentence is confident",
         hi > lo and hi >= AS.GATE_THRESHOLDS["strict"], (hi, lo))
    q = "How many people came?"
    gate("a weak support is rejected by the strict gate",
         AS.gate(q, "5", support=0.3, top_score=10.0, mode="strict")[0] is False)
    gate("a strong typed count is accepted by the strict gate",
         AS.gate(q, "5", support=1.0, top_score=80.0, mode="strict")[0] is True)
    gate("a negated question is rejected by the strict gate",
         AS.gate("How many people did not come?", "5", support=1.0,
                 top_score=80.0, mode="strict")[0] is False)
    gate("a non-typed qtype is rejected by the strict gate",
         AS.gate("Who came?", "Alice", support=1.0, top_score=80.0,
                 mode="strict")[0] is False)
    gate("an empty value is never allowed",
         AS.gate(q, "", support=1.0, top_score=80.0, mode="strict")[0] is False)
    gate("support alone cannot pass (the sentence score gates it)",
         AS.gate(q, "5", support=1.0, top_score=0.0, mode="strict")[0] is False)
    os.environ["REBAR_QA_GATE"] = "off"
    gate("off keeps the answer", AS.gate("q?", "x", support=0.0)[0] is True)
    os.environ["REBAR_QA_GATE"] = "shadow"
    gate("shadow keeps the answer",
         AS.gate("q?", "x", support=0.0)[0] is True and AS.gate_mode() == "shadow")
    os.environ["REBAR_QA_GATE"] = "nonsense"
    gate("an unknown gate mode falls back to shadow",
         AS.gate_mode() == "shadow")
    restore(saved)


def main():
    for fn in (test_mode, test_kinds, test_weak, test_choose, test_collect,
               test_refine_arbitrate, test_answer_shape_patterns,
               test_select_refuses_wrong_shape, test_state_gating,
               test_gate):
        fn()
    print("\n%s" % ("ok" if not fails else "%d failed" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
