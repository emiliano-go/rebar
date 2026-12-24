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



# ------------------------------------------------ non-numeric state updates

def stmt(date, text, turn=0, speaker="", subject="", value=""):
    return {"date": date, "speaker": speaker, "polarity": 1,
            "subject": subject or text[:40], "attribute": "", "predicate": "",
            "value": value, "kind": "event", "turn_index": turn,
            "evidence_span": {"text": text, "doc_id": date}}


class ClaimLedger:
    def __init__(self, claims):
        self.entries = []
        self.claims = claims


def claim(sentence, date="2023-05-21", turn=1, doc="s000"):
    return {"sentence": sentence, "session_date": date, "turn": turn,
            "session_id": doc, "speaker": "", "attrs": {"doc_id": doc}}


def test_latest_non_numeric_value():
    led = FakeLedger([
        stmt("2023-05-21", "I'm thinking about visiting Rachel who recently "
             "moved to a new apartment in the city.", turn=1),
        stmt("2023-05-26", "My friend Rachel actually just moved back to the "
             "suburbs again, so I was thinking of somewhere quiet.", turn=2),
    ])
    got = SR.best_state(
        "Where did Rachel move to after her recent relocation?", led)
    gate("a later restatement of a place replaces the earlier one",
         got and got["value"] == "the suburbs", got)


def test_same_date_message_order():
    led = FakeLedger([
        stmt("2023-05-21", "Rachel, an old colleague from my previous company, "
             "currently at TechConnect.", turn=2),
        stmt("2023-05-21", "Speaking of Rachel, she is currently at TechCorp.",
             turn=8),
    ])
    got = SR.best_state("What company is Rachel currently at?", led)
    gate("same-date statements resolve by message order",
         got and got["value"] == "TechCorp", got)


def test_claim_log_source():
    led = ClaimLedger([
        claim("Assistant: She works at TechConnect.", date="2023-05-21",
              turn=3),
        claim("By the way, Rachel who's currently at TechCorp.", date="2023-05-22",
              turn=5),
    ])
    got = SR.best_state(
        "What company is Rachel, an old colleague from my previous company, "
        "currently working at?", led)
    gate("the claim log supplies non-numeric state statements",
         got and got["value"] == "TechCorp", got)


def test_update_cues_same_sentence():
    led = FakeLedger([
        stmt("2023-05-27", "By the way, I just changed my last name and my old "
             "name was Johnson, but now it's Winters.", turn=1),
    ])
    prev = SR.best_state("What was my last name before I changed it?", led)
    cur = SR.best_state("What is my current last name?", led)
    gate("an old/now sentence answers a before question with the old value",
         prev and prev["value"] == "Johnson", prev)
    gate("the same sentence answers a current question with the new value",
         cur and cur["value"] == "Winters", cur)


def test_previous_and_current_status():
    led = FakeLedger([
        stmt("2023-05-21", "I just hit 20,000 miles and am eligible for Premier "
             "Silver status.", turn=2),
        stmt("2023-05-28", "I just reached Premier Gold status on United.",
             turn=3),
    ])
    prev = SR.best_state(
        "What was my previous frequent flyer status on United Airlines "
        "before I got the current status?", led)
    cur = SR.best_state("What is my current United Airlines status?", led)
    gate("a previous question reads the earlier status",
         prev and prev["value"] == "Premier Silver", prev)
    gate("a current question reads the later status",
         cur and cur["value"] == "Premier Gold", cur)


def test_initial_place_and_update():
    led = FakeLedger([
        stmt("2023-05-21", "I've been keeping my old sneakers under my bed for "
             "storage.", turn=1),
        stmt("2023-06-01", "I'm looking forward to storing my old sneakers in "
             "a shoe rack in my closet.", turn=4),
    ])
    initial = SR.best_state(
        "Where do I initially keep my old sneakers?", led)
    current = SR.best_state(
        "Where do I currently keep my old sneakers?", led)
    gate("an initial question reads the earliest storage place",
         initial and initial["value"] == "under my bed", initial)
    gate("a current question reads the latest storage place",
         current and current["value"] == "in a shoe rack in my closet",
         current)


def test_latest_trip_and_assistant_filter():
    led = FakeLedger([
        stmt("2023-05-21", "I was thinking about my recent family trip to "
             "Hawaii.", turn=1),
        stmt("2023-06-02", "I'm thinking of going to Paris, we just went there "
             "as a family last month.", turn=2),
        stmt("2023-06-03", "Assistant: You went to Rome on your family trip.",
             turn=3, speaker="assistant"),
    ])
    got = SR.best_state(
        "Where did I go on my most recent family trip?", led)
    gate("the latest trip is chosen and assistant text is ignored",
         got and got["value"] == "Paris", got)


def test_bare_number_does_not_beat_status():
    led = FakeLedger([
        stmt("2023-05-21", "I just hit 20,000 miles on United Airlines, "
             "which means I'm finally eligible for Premier Silver status.",
             turn=1),
    ])
    got = SR.best_state(
        "What was my previous frequent flyer status on United Airlines "
        "before I got the current status?", led)
    gate("a distance-only number does not mask a non-numeric status",
         got and got["value"] == "Premier Silver", got)


def test_question_cue_picks_the_value():
    led = FakeLedger([
        stmt("2023-06-30", "I've been loving my new Weber gas grill for "
             "quick weeknight dinners, and I'm currently obsessed with "
             "Kansas City Masterpiece BBQ sauce.", turn=1),
    ])
    got = SR.best_state(
        "What brand of BBQ sauce am I currently obsessed with?", led)
    gate("the cue the question asks beats an earlier favourite in the sentence",
         got and got["value"] == "Kansas City Masterpiece", got)



def test_how_often_is_not_a_state_fallback():
    led = FakeLedger([
        stmt("2023-05-21", "I play table tennis with my friends at the local park "
             "about 9 times a month.", turn=1),
    ])
    got = SR.best_state(
        "How often do I play table tennis with my friends at the local park?",
        led)
    gate("a frequency question does not fall back to a bare number",
         got is None, got)


def main():
    for fn in (test_latest_count, test_unit_beats_distance, test_recurrence,
               test_speaker_and_polarity, test_empty,
               test_latest_non_numeric_value, test_same_date_message_order,
               test_claim_log_source, test_update_cues_same_sentence,
               test_previous_and_current_status, test_initial_place_and_update,
               test_latest_trip_and_assistant_filter,
               test_how_often_is_not_a_state_fallback,
               test_bare_number_does_not_beat_status,
               test_question_cue_picks_the_value):
        fn()
    print("\n%s" % ("ok" if not fails else "%d failed" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
