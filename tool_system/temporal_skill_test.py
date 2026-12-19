#!/usr/bin/env python3
"""Temporal skill: every date shape pinned, verified, and mutation-tested.

The base is 2026-12-18 (a Friday) and is injected everywhere; the module is
never allowed to read the clock for an injected base. Three properties are
checked for each shape:

1. it parses to the exact expected day, span or datetime;
2. an independent verifier confirms it ("verified") or honestly declines
   ("checked") - never verifies a shape it has no check for;
3. a wrong claim one day (or one minute) off is refuted, or the shape is
   gated "checked" and therefore never labelled verified.

Cases that the stdlib prototype's verifier false-accepted are listed
separately: "this wednesday" one week late, "next quarter" a quarter late,
and "end of quarter" a quarter late.

Run from anywhere:
    .venv/bin/python tool_system/temporal_skill_test.py
"""
import datetime as dt
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(HERE)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core_py import temporal  # noqa: E402

FAILS = []
BASE = dt.date(2026, 12, 18)  # Friday, pinned


def check(name, cond, detail=""):
    print("  %-64s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:140] if not cond else "")))
    if not cond:
        FAILS.append(name)


def day(iso):
    return {"kind": "day", "date": iso}


def span(start, end):
    return {"kind": "range", "start": start, "end": end}


def at(stamp):
    return {"kind": "datetime", "datetime": stamp, "date": stamp[:10]}


# (text, base, expected parse result, expected status)
CASES = [
    # -- new weekday directions
    ("last friday", BASE, day("2026-12-11"), "verified"),
    ("next friday", BASE, day("2026-12-25"), "verified"),
    ("this wednesday", BASE, day("2026-12-16"), "verified"),
    ("next monday", BASE, day("2026-12-21"), "verified"),
    # -- quarters
    ("next quarter", BASE, day("2027-01-01"), "verified"),
    ("this quarter", BASE, day("2026-10-01"), "verified"),
    ("last quarter", BASE, day("2026-07-01"), "verified"),
    ("end of quarter", BASE, day("2026-12-31"), "verified"),
    ("end of next quarter", BASE, day("2027-03-31"), "verified"),
    # -- business days
    ("in 3 business days", BASE, day("2026-12-23"), "verified"),
    ("5 business days from now", BASE, day("2026-12-25"), "verified"),
    ("2 business days from now", BASE, day("2026-12-22"), "verified"),
    # -- month shapes
    ("end of month", BASE, day("2026-12-31"), "verified"),
    ("end of month", dt.date(2028, 2, 3), day("2028-02-29"), "verified"),
    ("end of next month", BASE, day("2027-01-31"), "verified"),
    ("mid month", BASE, day("2026-12-15"), "verified"),
    ("mid-January", BASE, day("2027-01-15"), "verified"),
    # -- clock offsets (date base is midnight)
    ("in 2 hours", BASE, at("2026-12-18T02:00:00"), "verified"),
    ("in 90 minutes", BASE, at("2026-12-18T01:30:00"), "verified"),
    ("in 2 hours", dt.datetime(2026, 12, 18, 23, 30),
     at("2026-12-19T01:30:00"), "verified"),
    # -- holiday / ISO anchored offsets
    ("10 days after Christmas", BASE, day("2027-01-04"), "verified"),
    ("2 months after 2026-01-31", BASE, day("2026-03-31"), "verified"),
    ("2026-12-25 + 5 days", BASE, day("2026-12-30"), "verified"),
    # -- numeric and ISO dates
    ("25/12/2026", BASE, day("2026-12-25"), "verified"),
    ("2026-12-25", BASE, day("2026-12-25"), "verified"),
    # -- plain relative days
    ("yesterday", BASE, day("2026-12-17"), "verified"),
    ("today", BASE, day("2026-12-18"), "verified"),
    ("tomorrow", BASE, day("2026-12-19"), "verified"),
    # -- spans: "from" is forward, "between" is the current week
    ("from Monday to Wednesday", BASE, span("2026-12-21", "2026-12-23"),
     "verified"),
    ("between monday and wednesday", BASE, span("2026-12-14", "2026-12-16"),
     "verified"),
    ("from friday to monday", BASE, span("2026-12-18", "2026-12-21"),
     "verified"),
    # -- pre-existing shapes that must not regress
    ("day after tomorrow", BASE, day("2026-12-20"), "verified"),
    ("the day before yesterday", BASE, day("2026-12-16"), "verified"),
    ("in two weeks", BASE, day("2027-01-01"), "verified"),
    ("3 days from now", BASE, day("2026-12-21"), "verified"),
    ("a week from monday", BASE, day("2026-12-21"), "verified"),
    ("two weeks before today", BASE, day("2026-12-04"), "verified"),
    # -- parsed by design but with no independent check: the gate in action
    ("start of month", BASE, day("2026-12-01"), "checked"),
]

# The stdlib prototype accepted these wrong claims. Each is refuted now.
FALSE_ACCEPTS = [
    ("this wednesday", "2026-12-23", "a week late, same weekday"),
    ("next quarter", "2027-04-01", "a quarter late, still a boundary"),
    ("end of quarter", "2027-03-31", "a quarter late, still a month end"),
]


def main():
    print("temporal_skill: pinned base %s (%s)"
          % (BASE, BASE.strftime("%A")))

    print("\n1. parse table")
    for text, base, want, status in CASES:
        got = temporal.parse(text, base)
        check("%r @ %s" % (text, base), got == want, got)

    print("\n2. status gate: verified only with an independent check")
    for text, base, want, status in CASES:
        detail = temporal.parse_with_status(text, base)
        check("%r -> %s" % (text, status),
              detail["status"] == status, detail)
        check("%r accepted only when verified" % text,
              detail["accepted"] == (status == "verified"), detail)
        if detail["status"] == "verified":
            check("%r verified names its check" % text,
                  detail["check"] not in ("", "none"), detail)
        else:
            check("%r checked has no check" % text,
                  detail["check"] == "none", detail)

    print("\n3. mutations: wrong claims are refuted or gated, never verified")
    caught = gated = slipped = 0
    for text, base, want, status in CASES:
        if want["kind"] == "day":
            bads = [{"kind": "day",
                     "date": (dt.date.fromisoformat(want["date"])
                              + dt.timedelta(days=n)).isoformat()}
                    for n in (-7, -1, 1, 7)]
        elif want["kind"] == "datetime":
            bads = [{"kind": "datetime",
                     "datetime": (dt.datetime.fromisoformat(want["datetime"])
                                  + dt.timedelta(minutes=n)).isoformat()}
                    for n in (-1, 1)]
        else:
            start = dt.date.fromisoformat(want["start"])
            end = dt.date.fromisoformat(want["end"])
            bads = []
            for n in (-7, -1, 1, 7):
                shift = dt.timedelta(days=n)
                bads.append({"kind": "range",
                             "start": (start + shift).isoformat(),
                             "end": want["end"]})
                bads.append({"kind": "range", "start": want["start"],
                             "end": (end + shift).isoformat()})
        for bad in bads:
            got = temporal.verify(text, base, bad)
            if got["status"] == "verified":
                slipped += 1
                check("%r mutation %s stays unverified" % (text, bad),
                      False, got)
            elif got["status"] == "rejected":
                caught += 1
            else:
                gated += 1
                check("%r mutation %s is gated checked" % (text, bad),
                      status == "checked", got)
    print("     mutations: rejected=%d gated_checked=%d false_accepted=%d"
          % (caught, gated, slipped))

    print("\n4. previously false-accepted claims")
    for text, wrong, why in FALSE_ACCEPTS:
        got = temporal.verify(text, BASE, wrong)
        check("%r %s (%s)" % (text, wrong, why),
              got["status"] == "rejected", got)

    print("\n5. gold invariants")
    real_dt = temporal._dt

    class _NoClockDate(dt.date):
        @classmethod
        def today(cls):
            raise AssertionError("temporal read the clock with an injected base")

    class _Shim:
        date = _NoClockDate
        datetime = real_dt.datetime
        timedelta = real_dt.timedelta
        time = real_dt.time

    temporal._dt = _Shim()
    try:
        ok = True
        for text, base, want, status in CASES:
            if temporal.parse(text, base) != want:
                ok = False
        check("no clock read: every case parses with base injected", ok)
    except AssertionError as exc:
        check("no clock read: every case parses with base injected", False, exc)
    finally:
        temporal._dt = real_dt

    for bad, base in (("32/13/2026", BASE), ("2026-02-30", BASE),
                      ("from monday to blursday", BASE), ("", BASE),
                      (None, BASE)):
        check("invalid input safe: %r" % (bad,),
              temporal.parse(bad, base) is None,
              temporal.parse(bad, base))
    check("empty result has no status to overclaim",
          temporal.parse_with_status("no day here", BASE)["status"]
          == "unresolved",
          temporal.parse_with_status("no day here", BASE))

    print("\nTEMPORAL-SKILL-%s: %d gate(s) failed"
          % ("OK" if not FAILS else "FAIL", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
