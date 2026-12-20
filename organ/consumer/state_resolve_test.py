#!/usr/bin/env python3
"""Gates for state_resolve: the latest dated value, not the nearest number.

Synthetic ledger entries only: no archive, no organ binary, no benchmark.
The failure pinned here is a reader that returns "3 months ago" for a weight
question, or an old count from a restated one.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import state_resolve as SR  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


class FakeLedger:
    def __init__(self, entries):
        self.entries = entries


def entry(date, subject, value="", attribute="", predicate="", speaker="user",
          polarity=1, text=""):
    return {"date": date, "speaker": speaker, "polarity": polarity,
            "subject": subject, "attribute": attribute, "predicate": predicate,
            "value": value, "kind": "event",
            "evidence_span": {"text": text or subject}}


def test_latest_count():
    led = FakeLedger([
        entry("2023-08-11", "three tops", predicate="bought"),
        entry("2023-09-30", "five tops", predicate="got"),
    ])
    got = SR.best_state("How many tops have I bought from H&M so far?", led)
    gate("a restated count resolves to the later statement",
         got and got["value"] == "five", got)


def test_unit_beats_distance():
    led = FakeLedger([
        entry("2023-06-21", "going consistently to the gym 3 months ago",
              text="I've been going consistently to the gym 3 months ago"),
        entry("2023-06-21", "lost 10 pounds since I started going to the gym",
              text="I've lost 10 pounds since I started going to the gym "
                   "3 months ago"),
    ])
    got = SR.best_state(
        "How much weight have I lost since I started going to the gym "
        "consistently?", led)
    gate("the asked unit (pounds) outranks a nearer time number",
         got and got["value"] == "10", got)


def test_recurrence():
    led = FakeLedger([
        entry("2023-04-03", "a therapy session with dr",
              attribute="by the way", value="yes"),
        entry("2023-11-03", "dr. smith every week", predicate="see",
              text="I see dr. smith every week"),
    ])
    got = SR.best_state("How often do I see my therapist, Dr. Smith?", led)
    gate("how often reads the recurrence phrase",
         got and got["value"] == "every week", got)


def test_speaker_and_polarity():
    led = FakeLedger([
        entry("2023-09-30", "five tops", speaker="assistant"),
        entry("2023-09-30", "six tops", polarity=-1),
        entry("2023-08-11", "three tops"),
    ])
    got = SR.best_state("How many tops have I bought?", led)
    gate("assistant statements and negations are not the person's state",
         got and got["value"] == "three", got)


def test_empty():
    gate("an empty ledger has no state", SR.best_state("q?", FakeLedger([])) is None)
    gate("no ledger has no state", SR.best_state("q?", None) is None)


def main():
    for fn in (test_latest_count, test_unit_beats_distance, test_recurrence,
               test_speaker_and_polarity, test_empty):
        fn()
    print("\n%s" % ("ok" if not fails else "%d failed" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
