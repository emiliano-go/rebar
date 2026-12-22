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

from organ.consumer import answer_select as AS  # noqa: E402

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
    gate("unset is off", AS.mode() == "off" and not AS.enabled())
    os.environ["REBAR_ANSWER_ARB"] = "shadow"
    gate("shadow is enabled but not on", AS.enabled() and AS.mode() == "shadow")
    os.environ["REBAR_ANSWER_ARB"] = "nonsense"
    gate("an unknown mode falls back to off", AS.mode() == "off")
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
    gate("a passage is a kind", AS.kind_of(" ".join(["word"] * 20)) == "passage")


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


def test_gate():
    saved = env(REBAR_QA_GATE=None)
    gate("the gate defaults to strict",
         AS.gate_mode() == "strict", AS.gate_mode())
    hi = AS.answer_confidence(1.0, 80.0)
    lo = AS.answer_confidence(0.3, 10.0)
    gate("full support over a strong sentence is confident",
         hi > lo and hi >= AS.GATE_THRESHOLDS["strict"], (hi, lo))
    q = "How many people came?"
    gate("a weak support is rejected by the strict gate",
         AS.gate(q, "5", support=0.3, top_score=10.0)[0] is False)
    gate("a strong typed count is accepted by the strict gate",
         AS.gate(q, "5", support=1.0, top_score=80.0)[0] is True)
    gate("a negated question is rejected by the strict gate",
         AS.gate("How many people did not come?", "5", support=1.0,
                 top_score=80.0)[0] is False)
    gate("a non-typed qtype is rejected by the strict gate",
         AS.gate("Who came?", "Alice", support=1.0, top_score=80.0)[0] is False)
    gate("an empty value is never allowed",
         AS.gate(q, "", support=1.0, top_score=80.0)[0] is False)
    gate("support alone cannot pass (the sentence score gates it)",
         AS.gate(q, "5", support=1.0, top_score=0.0)[0] is False)
    os.environ["REBAR_QA_GATE"] = "off"
    gate("off keeps the answer", AS.gate("q?", "x", support=0.0)[0] is True)
    os.environ["REBAR_QA_GATE"] = "shadow"
    gate("shadow keeps the answer",
         AS.gate("q?", "x", support=0.0)[0] is True and AS.gate_mode() == "shadow")
    os.environ["REBAR_QA_GATE"] = "nonsense"
    gate("an unknown gate mode falls back to strict",
         AS.gate_mode() == "strict")
    restore(saved)


def main():
    for fn in (test_mode, test_kinds, test_weak, test_choose, test_collect,
               test_refine_arbitrate, test_gate):
        fn()
    print("\n%s" % ("ok" if not fails else "%d failed" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
