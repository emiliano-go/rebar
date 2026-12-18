#!/usr/bin/env python
"""Regression suite for training/bound_rules.py.

Plain script because pytest is not installed in the venv:

    .venv/bin/python training/bound_rules_test.py

Prints one PASS line per check, then OK and exits 0. Any failure prints FAIL,
a summary, and exits 1. Runtime is a few hundred ms (the optional 372-row
train identity check dominates).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bound_rules as BR  # noqa: E402

TRAIN = "/var/tmp/ptr2-stage/cmdcopy/train.jsonl"

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def rules(text, family, out):
    return BR.apply_rules({"text": text, "family": family, "out": out})


# ---------------------------------------------------------------- time parsing
def test_times():
    print("-- time parsing")
    req = "set up a meteing with Makefilefile for 21/12/26 at 5::45pm"
    check("req_time double colon normalises",
          BR.req_time(req) == "5:45pm", repr(BR.req_time(req)))
    check("req_time double colon never falls back to 45pm",
          BR.req_time("at 5::45pm") != "45pm", repr(BR.req_time("at 5::45pm")))
    check("req_time rejects a colon fragment",
          BR.req_time("meet at 5:45:30pm") is None,
          repr(BR.req_time("meet at 5:45:30pm")))
    check("clean_time double colon", BR.clean_time("5::45pm") == "5:45pm",
          repr(BR.clean_time("5::45pm")))
    check("clean_time compact digits", BR.clean_time("930") == "9:30",
          repr(BR.clean_time("930")))
    check("clean_time ppm typo", BR.clean_time("5:45ppm") == "5:45pm",
          repr(BR.clean_time("5:45ppm")))
    normal = [BR.req_time("at 8:30am"), BR.req_time("at 5:45pm"),
              BR.req_time("lunch at noon"), BR.req_time("at 14:30")]
    check("req_time normal forms",
          normal == ["8:30am", "5:45pm", "noon", "14:30"], repr(normal))
    check("req_time no time", BR.req_time("nothing here") is None)
    check("clean_time repeated digit hour", BR.clean_time("111am") == "11am",
          repr(BR.clean_time("111am")))
    check("clean_time noon typo", BR.clean_time("nooon") == "noon",
          repr(BR.clean_time("nooon")))
    check("req_time noon typo", BR.req_time("around nooon") == "noon",
          repr(BR.req_time("around nooon")))
    check("req_time keeps spaced am/pm",
          BR.req_time("meet at 4:30 pm") == "4:30 pm",
          repr(BR.req_time("meet at 4:30 pm")))
    check("req_time half past", BR.req_time("at half past four")
          == "half past four", repr(BR.req_time("at half past four")))
    check("req_time o'clock", BR.req_time("at seven o'clock")
          == "seven o'clock", repr(BR.req_time("at seven o'clock")))
    check("req_time word hour and minutes",
          BR.req_time("at two thirty") == "two thirty",
          repr(BR.req_time("at two thirty")))


# ------------------------------------------------------------- date parsing
def test_dates():
    print("-- date parsing")
    check("req_day numeric beats anchor word",
          BR.req_day("meeting with Today for 15/12/26 at 11am") == "15/12/26",
          repr(BR.req_day("meeting with Today for 15/12/26 at 11am")))
    check("req_day weekday after marker",
          BR.req_day("meeting with 15 Bob on Monday at 3pm") == "Monday",
          repr(BR.req_day("meeting with 15 Bob on Monday at 3pm")))
    check("req_day month-day",
          BR.req_day("meeting on December 24th at 3pm") == "December 24th",
          repr(BR.req_day("meeting on December 24th at 3pm")))
    check("req_day month-day word ordinal",
          BR.req_day("plan something for may fifth at noon") == "may fifth",
          repr(BR.req_day("plan something for may fifth at noon")))
    check("req_day keeps next modifier",
          BR.req_day("meet on next Tuesday at noon") == "next Tuesday",
          repr(BR.req_day("meet on next Tuesday at noon")))
    check("req_day ordinal date",
          BR.req_day("on the 1st of March at eight am") == "the 1st of March",
          repr(BR.req_day("on the 1st of March at eight am")))
    check("req_day fuzzy weekday keeps case",
          BR.req_day("meeting with Bob on Friady at 11am") == "Friday",
          repr(BR.req_day("meeting with Bob on Friady at 11am")))
    got = rules("set up a meeting with Today for 15/12/26 at 11am",
                "cmdcopy-meet",
                "schedule a meeting with Today for 15/12/26 at 11am")
    check("meeting for-date canonicalises",
          got == "schedule a meeting with Today on 15/12/26 at 11am", repr(got))
    got = rules("set up a meeting with Today for 15/12/26 at 11am",
                "cmdcopy-meet",
                "schedule a meeting with Today on Today at 11am")
    check("meeting date slot not the anchor word",
          got == "schedule a meeting with Today on 15/12/26 at 11am", repr(got))
    got = rules("i need to see Associative on wednesday, around 111am",
                "cmdcopy-meet",
                "schedule a meeting with Associative on wednesday at 11am")
    check("meeting repeated-digit time stays 11am",
          got == "schedule a meeting with Associative on wednesday at 11am",
          repr(got))


# ------------------------------------------- gold targets are left untouched
IDENTITY = [
    ("val-read", "add substantial to my reading list", "cmdcopy-read",
     "add substantial to my reading list"),
    ("val-shop", "put accordingly on my shopping list", "cmdcopy-shop",
     "add accordingly to my shopping list"),
    ("val-fact", "rememebr that my router is royalty-free", "cmdcopy-fact",
     "remember that my router is royalty-free"),
    ("val-meet", "schedule a meeting with silently on Monday at 10:00",
     "cmdcopy-meet", "schedule a meeting with silently on Monday at 10:00"),
    ("fresh-fact",
     "note that my heating is --enable-single-help-strings when you get a "
     "chance", "cmdcopy-fact",
     "remember that my heating is --enable-single-help-strings"),
    ("fresh-meet", "schedule a meeting with terse on Friday at 5:45pm",
     "cmdcopy-meet", "schedule a meeting with terse on Friday at 5:45pm"),
    ("fresh-shop", "we need concepts from the store", "cmdcopy-shop",
     "add concepts to my shopping list"),
    ("fresh-read", "i want to read ctime", "cmdcopy-read",
     "add ctime to my reading list"),
    # regression: req_time used to return "45pm" here and corrupt the target
    ("fresh-47",
     "set up a meteing with Makefilefile for 21/12/26 at 5::45pm",
     "cmdcopy-meet",
     "schedule a meeting with Makefilefile on 21/12/26 at 5:45pm"),
]


def test_gold_identity():
    print("-- gold targets unchanged")
    for name, text, fam, target in IDENTITY:
        got = rules(text, fam, target)
        check("gold identity %s" % name, got == target, "got %r" % got)
    if os.path.exists(TRAIN):
        rows = [json.loads(l) for l in open(TRAIN)]
        bad = []
        for i, r in enumerate(rows):
            tgt = r["target"].strip()
            if rules(r["text"], r["family"], tgt) != tgt:
                bad.append(i)
        check("gold identity train (%d rows)" % len(rows), not bad,
              "corrupted rows %s" % bad[:5])
    else:
        print("SKIP gold identity train: %s absent" % TRAIN)


# ------------------------------------------------------- target independence
def test_target_independence():
    print("-- target independence")
    row = {"text": "rememebr that my router is royalty-free",
           "family": "cmdcopy-fact",
           "out": "remember that my router is royalty-free"}
    only = BR.apply_rules(dict(row))  # exactly text/family/out
    extra = BR.apply_rules(dict(row, target="WRONG", values=["WRONG"]))
    check("apply_rules accepts only text/family/out",
          only == "remember that my router is royalty-free", repr(only))
    check("apply_rules ignores target/values", only == extra, repr(extra))


# ---------------------------------------------------------------- idempotence
def test_idempotence():
    print("-- idempotence")
    fixtures = [(n, t, f, o) for n, t, f, o in IDENTITY]
    for name, ((pos, _wp), (noop, _wn)) in RULE_CASES.items():
        fixtures.append((name + "-pos", pos["text"], pos["family"],
                         pos["out"]))
        fixtures.append((name + "-noop", noop["text"], noop["family"],
                         noop["out"]))
    for name, text, fam, out in fixtures:
        once = rules(text, fam, out)
        twice = rules(text, fam, once)
        check("idempotent %s" % name, once == twice,
              "%r -> %r -> %r" % (out, once, twice))


# --------------------------------------------- one positive + no-op per rule
# rule name -> (positive (row, expected), no-op (row, expected))
RULE_CASES = {
    "rule_complete": (
        ({"text": "i want to read foo", "family": "cmdcopy-read",
          "out": "add foo"}, "add foo to my reading list"),
        ({"text": "i want to read foo", "family": "cmdcopy-read",
          "out": "add foo to my reading list"}, "add foo to my reading list"),
    ),
    "rule_fact_comma": (
        ({"text": "note that my car is red, thanks", "family": "cmdcopy-fact",
          "out": "remember that my car is red, thanks"},
         "remember that my car is red"),
        ({"text": "note that my car is red", "family": "cmdcopy-fact",
          "out": "remember that my car is red"},
         "remember that my car is red"),
    ),
    "rule_fact_um": (
        ({"text": "note that my car is red um", "family": "cmdcopy-fact",
          "out": "remember that my car is red um"},
         "remember that my car is red"),
        ({"text": "note that my car is red", "family": "cmdcopy-fact",
          "out": "remember that my car is red"},
         "remember that my car is red"),
    ),
    "rule_listname": (
        ({"text": "add foo", "family": "cmdcopy-read",
          "out": "add foo to my shopping list"},
         "add foo to my reading list"),
        ({"text": "add foo", "family": "cmdcopy-read",
          "out": "add foo to my reading list"}, "add foo to my reading list"),
    ),
    "rule_meet_date": (
        ({"text": "i need to see Ana on wednesday at 3pm",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Ana on tuesday at 3pm"},
         "schedule a meeting with Ana on wednesday at 3pm"),
        ({"text": "i need to see Ana on wednesday at 3pm",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Ana on wednesday at 3pm"},
         "schedule a meeting with Ana on wednesday at 3pm"),
    ),
    "rule_meet_time": (
        ({"text": "i need to see Ana on wednesday at 5pm",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Ana on wednesday at 3pm"},
         "schedule a meeting with Ana on wednesday at 5pm"),
        ({"text": "i need to see Ana on wednesday at 5pm",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Ana on wednesday at 5pm"},
         "schedule a meeting with Ana on wednesday at 5pm"),
    ),
    "rule_meet_for": (
        ({"text": "set up a meeting with Bob for 15/12/26 at 11am",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Bob for 15/12/26 at 11am"},
         "schedule a meeting with Bob on 15/12/26 at 11am"),
        ({"text": "set up a meeting with Bob on 15/12/26 at 11am",
          "family": "cmdcopy-meet",
          "out": "schedule a meeting with Bob on 15/12/26 at 11am"},
         "schedule a meeting with Bob on 15/12/26 at 11am"),
    ),
}


def test_each_rule():
    print("-- each rule positive and no-op")
    for fn in BR.RULES:
        cases = RULE_CASES.get(fn.__name__)
        check("cases exist for %s" % fn.__name__, cases is not None)
        if not cases:
            continue
        (pos, want_pos), (noop, want_noop) = cases
        got = fn(dict(pos), BR.first_line(pos["out"]))
        check("%s positive" % fn.__name__,
              got == want_pos and got != pos["out"],
              "got %r want %r" % (got, want_pos))
        got = fn(dict(noop), BR.first_line(noop["out"]))
        check("%s no-op" % fn.__name__, got == want_noop == noop["out"],
              "got %r" % (got,))


# --------------------------------------------------------------- family_of
HELD_OUT = [
    ("cmdcopy-fact",
     "note that my heating is --enable-single-help-strings when you get a "
     "chance"),
    ("cmdcopy-meet", "schedule a meeting with terse on Friday at 5:45pm"),
    ("cmdcopy-read", "i want to read ctime"),
    ("cmdcopy-shop", "we need concepts from the store"),
]
FAMILIES = {"cmdcopy-fact", "cmdcopy-meet", "cmdcopy-read", "cmdcopy-shop"}


def test_family_of():
    print("-- family_of")
    for fam, text in HELD_OUT:
        got = BR.family_of(text)
        check("family_of %s" % fam, got == fam, "got %r" % got)
    for text in ("", "zzz qqq", "???"):
        got = BR.family_of(text)
        check("family_of fallback %r does not crash" % text,
              got in FAMILIES, "got %r" % got)
    # known hard row: the malformed-time request is classified read, not meet
    got = BR.family_of("set up a meteing with Makefilefile for 21/12/26 at "
                       "5::45pm")
    check("family_of malformed-time request returns a family",
          got in FAMILIES, "got %r" % got)
    # Misspelled list name still routes to the read family, not shop-by-list.
    for text in ("put subunit on my reaidng list",
                 "my reaidng list to, add mentioned"):
        got = BR.family_of(text)
        check("family_of typo reading %r" % text[:20],
              got == "cmdcopy-read", "got %r" % got)


def main():
    test_times()
    test_dates()
    test_gold_identity()
    test_target_independence()
    test_each_rule()
    test_idempotence()
    test_family_of()
    test_calendar_cues()
    test_meeting_fields()
    test_multiword_spans()
    test_general_dates_cues()
    if FAILS:
        print("FAILED %d/%d checks: %s"
              % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("PASS all %d checks" % CHECKS)
    print("OK")
    return 0



def test_calendar_cues():
    print("-- calendar cues")
    for text in ("set an event for friday",
                 "remind me after ten minutes",
                 "add meeting reminder for sunday with my parents",
                 "mark today as the start of my diet",
                 "put it in my calendar first week of june"):
        got = BR.family_of(text)
        check("calendar cue %r" % text[:28], got == "cmdcopy-meet",
              "got %r" % got)
    # an explicit list destination keeps the list family
    for text, fam in (("add event tickets to my reading list",
                      "cmdcopy-read"),
                      ("put party supplies on my shopping list",
                       "cmdcopy-shop"),
                      ("my boiler is 30 psi", "cmdcopy-fact")):
        got = BR.family_of(text)
        check("calendar guard %r" % text[:28], got == fam, "got %r" % got)


def test_meeting_fields():
    print("-- meeting fields")
    check("req_day plural weekday", BR.req_day("meet on fridays") == "fridays",
          BR.req_day("meet on fridays"))
    check("req_day numeric", BR.req_day("lunch on 21/12/26") == "21/12/26",
          BR.req_day("lunch on 21/12/26"))
    check("req_time dotted pm", BR.req_time("call at two p. m.") == "two p. m.",
          BR.req_time("call at two p. m."))
    check("req_time word am", BR.req_time("call at ten am") == "ten am",
          BR.req_time("call at ten am"))
    check("req_time noon", BR.req_time("lunch at noon") == "noon",
          BR.req_time("lunch at noon"))


def test_multiword_spans():
    print("-- multi-word spans")
    for text, want in (
            ("got a meeting with Olga the 12th of next month at five-ish",
             "the 12th of next month"),
            ("schedule Ruth the first Monday of February 16:30",
             "the first Monday of February"),
            ("i'm meeting Camila on 2026-12-19 at mid-afternoon",
             "2026-12-19"),
            ("meeting with Hiro moved to Feb 14 at around midday", "Feb 14"),
            ("note down a meeting with Nkechi, 1 Jan 2027, lunchtime",
             "1 Jan 2027"),
            ("stand-up with Sunita on Feb 14 at 9 in the morning",
             "Feb 14")):
        check("req_day %r" % text[:24], BR.req_day(text) == want,
              repr(BR.req_day(text)))
    for text, want in (
            ("at quarter past nine", "quarter past nine"),
            ("at half eleven", "half eleven"),
            ("at 9 in the morning", "9 in the morning"),
            ("at mid-afternoon", "mid-afternoon"),
            ("at 4 o'clock sharp", "4 o'clock sharp"),
            ("at twenty to three", "twenty to three"),
            ("at around midday", "around midday"),
            ("at a quarter to six", "a quarter to six")):
        check("req_time %r" % text, BR.req_time(text) == want,
              repr(BR.req_time(text)))
    # General calendar cues: date+time, appointment words and actions.
    for text in ("catch up with Dana Dec 22 at 8 o'clock",
                 "coffee with Sam tomorrow at noon",
                 "diary: Lee, 22nd December, 9 in the morning",
                 "interview with Pat on Thursday at 12:10",
                 "book a room for a meeting with Ana on Dec 22 at 7:15"):
        check("calendar cue %r" % text[:24], BR.family_of(text)
              == "cmdcopy-meet", BR.family_of(text))


def test_general_dates_cues():
    print("-- general dates and cues")
    day_cases = [
        ("schedule a meeting on December 25", "December 25"),
        ("meet on 25th December", "25th December"),
        ("meet on the 25th", "the 25th"),
        ("on the fifteenth", "fifteenth"),
        # req_day keeps the request modifier (master behaviour); the target
        # template drops it to match the dataset's bare-weekday convention.
        ("next Monday at noon", "next Monday"),
        ("vacation next month", "next month"),
        ("repeat every friday", "every friday"),
        ("15/12/26", "15/12/26"),
        ("feb four at two p. m.", "feb four"),
    ]
    for text, want in day_cases:
        got = BR.req_day(text)
        check("req_day %r" % text[:24], got == want, "got %r" % got)
    time_cases = [
        ("ten minutes before", "ten minutes before"),
        ("at five p. m.", "five p. m."),
        ("in the morning", "morning"),
        ("this weekend", "weekend"),
    ]
    for text, want in time_cases:
        got = BR.req_time(text)
        check("req_time %r" % text[:24], got == want, "got %r" % got)
    got = BR.rule_meet_date(
        {"family": "cmdcopy-meet", "text": "next Monday at noon"},
        "schedule a meeting with Bob on Sunday at 9am")
    check("rule_meet_date drops next modifier",
          got == "schedule a meeting with Bob on Monday at 9am", "got %r" % got)
    meet = ["today needs to be marked as my cheat day", "four p. m.",
            "add birthday with mom for next month",
            "set a timer for five minutes for cookies"]
    for text in meet:
        got = BR.family_of(text)
        check("general calendar cue %r" % text[:24], got == "cmdcopy-meet",
              "got %r" % got)
    for text, fam in (("my boiler is date-time, don't forget",
                       "cmdcopy-fact"),
                      ("add event tickets to my reading list",
                       "cmdcopy-read")):
        got = BR.family_of(text)
        check("general cue guard %r" % text[:24], got == fam, "got %r" % got)


if __name__ == "__main__":
    sys.exit(main())
