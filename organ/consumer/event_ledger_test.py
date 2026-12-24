"""Unit tests for the typed event ledger and its query algebra.

Synthetic archives only: each test names one typed operation (count, sum,
average, min/max, difference, interval, order, window, frequency) and one
date-resolution rule, so a failure identifies the mechanism rather than a
benchmark row.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "organ"),
                os.path.join(ROOT, "organ", "consumer"),
                os.path.join(ROOT, "model")]

from organ.consumer import event_ledger as EL          # noqa: E402
from organ.consumer import consumer_calendar as CAL    # noqa: E402
from organ.consumer import episodic_temporal as T      # noqa: E402


def _doc(*turns):
    """Dated user turns -> document text in the ingest's session shape."""
    from organ.consumer.ingest import session_markdown
    body = "\n\n".join(turns)
    raw = session_markdown("s1", "2023/05/24 (Wed) 10:00",
                           [{"role": "user", "content": body}])
    return raw.decode("latin-1") if isinstance(raw, (bytes, bytearray)) else raw


class TypedLedgerTest(unittest.TestCase):
    def test_event_has_every_typed_field(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I got a new silver necklace at the flea market."))
        led = EL.build_ledger(turns)
        ev = [e for e in led.events if e.attribute == "event"][0]
        self.assertEqual(ev.entity, "silver necklace")
        self.assertEqual(ev.action, "got")
        self.assertEqual(ev.date, (2023, 5, 24))
        self.assertTrue(ev.session)
        self.assertIsInstance(ev.turn, int)
        self.assertEqual(ev.speaker, "user")
        self.assertIn(EL._stems("silver").pop(), ev.stems)

    def test_restatement_is_one_event_not_two(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I got a silver necklace at the flea market.",
            "I got a silver necklace last weekend."))
        led = EL.build_ledger(turns)
        events = [e for e in led.events if e.attribute == "event"]
        self.assertEqual(EL.count(events), 1)

    def test_money_sum_and_average(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I paid $40 for bike lights.", "I paid $145 for a bike helmet."))
        led = EL.build_ledger(turns)
        money = [e for e in led.events if e.unit == "dollars"]
        self.assertEqual(EL.count(money), 2)
        self.assertEqual(EL.sum_quantity(money), 185)
        self.assertEqual(EL.avg_quantity(money), 92.5)
        self.assertEqual(EL.min_quantity(money), 40)
        self.assertEqual(EL.max_quantity(money), 145)
        self.assertEqual(EL.diff_quantity(145, 40), 105)

    def test_duration_quantities_keep_unit(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I jogged for 30 minutes.", "I did yoga for 2 hours."))
        led = EL.build_ledger(turns)
        hours = [e for e in led.events if e.unit == "hour"]
        minutes = [e for e in led.events if e.unit == "minute"]
        self.assertEqual([e.value for e in hours], [2.0])
        self.assertEqual([e.value for e in minutes], [30.0])

    def test_window_filter_excludes_outside_days(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc("I paid $10 on 2/1."))
        led = EL.build_ledger(turns)
        money = [e for e in led.events if e.unit == "dollars"]
        self.assertEqual(EL.count(EL.window(money, (2023, 2, 1),
                                            (2023, 2, 2))), 1)
        self.assertEqual(EL.count(EL.window(money, (2023, 3, 1),
                                            (2023, 3, 2))), 0)

    def test_order_first_last_and_interval(self):
        a = EL.Event(entity="a", action="x", date=(2023, 1, 10))
        b = EL.Event(entity="b", action="y", date=(2023, 1, 24))
        self.assertIs(EL.first([b, a]), a)
        self.assertIs(EL.last([b, a]), b)
        self.assertEqual(EL.interval_days(a, b), 14)

    def test_frequency_buckets(self):
        evs = [EL.Event(entity="x", date=(2023, 1, 10)),
               EL.Event(entity="x", date=(2023, 1, 11)),
               EL.Event(entity="x", date=(2023, 2, 1))]
        self.assertEqual(EL.frequency(evs, "month"),
                         {(2023, 1, 1): 2, (2023, 2, 1): 1})

    def test_typed_count_answers_how_many(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I got a new silver necklace.", "I got a gold necklace."))
        led = EL.build_ledger(turns)
        self.assertEqual(EL.answer_count(
            "How many necklaces did I get?", led), "2")

    def test_career_duration_is_total_minus_tenure(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I've been working professionally for 9 years.",
            "I've been working at NovaTech for about 4 years and 3 months now."))
        self.assertEqual(EL.answer_duration_difference(
            "How long have I been working before I started my current job "
            "at NovaTech?", turns), "4 years and 9 months")

    def test_booking_advance_adds_to_time_since_trip(self):
        from organ.consumer import event_organ as EO
        turns = EO.turns_from_doc(_doc(
            "I've been to SF before, exactly two months ago, for my best "
            "friend's wedding.",
            "I stayed in Haight-Ashbury for my best friend's wedding and "
            "had to book three months in advance."))
        self.assertEqual(EL.answer_booking_advance(
            "How many months ago did I book the Airbnb in San Francisco?",
            turns), "5 months ago")

    def test_duration_question_is_not_answered_by_a_count(self):
        from organ.consumer import event_organ as EO
        reads = _doc("I attended a workshop and bought a model kit.")
        self.assertEqual(EO.aggregate_for_doc(
            "How long have I been working before I started my current job "
            "at NovaTech?", reads), None)


class AnchorPrecisionTest(unittest.TestCase):
    def test_action_verb_is_part_of_the_phrase_identity(self):
        from organ.consumer import episodic_extract as X
        phrase = "rearranged my living room furniture"
        self.assertTrue(X._phrase_action_ok(
            phrase, X._phrase_stems(
                "Since I recently rearranged the furniture three weeks ago.")))
        self.assertFalse(X._phrase_action_ok(
            phrase, X._phrase_stems(
                "I recently got a new area rug for my living room a month "
                "ago.")))

    def test_since_when_splits_two_endpoints(self):
        self.assertEqual(T._interval(
            "How many days had passed since I bought X when I realized Y?"),
            ("day", "I bought X", "realized Y"))


class CalendarPointTest(unittest.TestCase):
    def test_last_week_point_is_seven_days_back(self):
        ms = CAL.mentions("I attended a meetup last week.", (2023, 5, 24))
        m = [x for x in ms if x["text"].lower() == "last week"][0]
        # The event day is a week ago; the window is still the whole week.
        self.assertEqual(m["date"], (2023, 5, 17))
        self.assertEqual((m["lo"], m["hi"]), ((2023, 5, 15), (2023, 5, 21)))

    def test_a_week_before_holiday_is_a_day(self):
        ms = CAL.mentions("I went a week before Black Friday.", (2023, 12, 10))
        days = [x["date"] for x in ms if x["kind"] == "relative-holiday"]
        self.assertEqual(days, [(2023, 11, 17)])

    def test_three_weeks_ago_dates_the_start(self):
        ms = CAL.mentions("I joined three weeks ago.", (2023, 5, 24))
        self.assertEqual([x["date"] for x in ms], [(2023, 5, 3)])

    def test_duration_between_clue_dates_in_months(self):
        self.assertEqual(T._dur_text(59, "How long had I been doing it?",
                                     (2023, 2, 27), (2023, 4, 27),
                                     hint="month"), "2 months")

    def test_duration_with_month_clue_but_short_span_reads_weeks(self):
        self.assertEqual(T._dur_text(9, "How long had I been using it?",
                                     (2023, 4, 30), (2023, 5, 9),
                                     hint="month"), "1 week")


if __name__ == "__main__":
    unittest.main()
