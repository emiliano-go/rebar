#!/usr/bin/env python3
"""Gates for the state-key organ: chains, intervals, selection, integration.

Pure Python on purpose: every gate builds a small history by hand and reads
the same public API the archive integration uses, so a failure names the
rule (event vs mention time, previous vs initial, owner scope) rather than
a tool-server round trip.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from organ.consumer import state_keys as SK  # noqa: E402


def hit(doc, start, text, score=1.0):
    return {"doc_id": doc, "version": 1, "start": start, "end": start + len(text),
            "section": "%s > %d" % (doc, start), "text": text, "score": score}


DATES = {"d0": "2023/01/10 (Tue) 09:00", "d1": "2023/03/05 (Sun) 09:00",
         "d2": "2023/07/20 (Thu) 09:00"}


class KeyTest(unittest.TestCase):
    def test_frame_and_cue_words_are_not_key(self):
        key = SK.key_stems("How many bikes do I currently own?")
        self.assertIn("bike", key)
        self.assertNotIn("current", key)
        self.assertNotIn("i", key)
        self.assertNotIn("own", key)

    def test_attribute_survives_short_question(self):
        self.assertEqual(SK.key_stems("Where is my old sneakers?"),
                         ["old", "sneak"])

    def test_intent_order(self):
        self.assertEqual(SK.intent("What was my previous time now?"), "previous")
        self.assertEqual(SK.intent("Where did I initially keep it?"), "initial")
        self.assertEqual(SK.intent("Where do I keep it at first?"), "initial")
        self.assertEqual(SK.intent("Where do I keep it currently?"), "current")
        self.assertIsNone(SK.intent("How many concerts did I attend in 2022?"))

    def test_as_of(self):
        self.assertEqual(SK.intent("Where did I live as of March 2023?"), "as_of")
        self.assertEqual(SK.as_of_time("Where did I live as of March 2023?"),
                         "March 2023")

    def test_answer_shape(self):
        self.assertEqual(SK.answer_shape("What was my personal best time?"),
                         "duration")
        self.assertEqual(SK.answer_shape("How many bikes do I own?"), "count")
        self.assertEqual(SK.answer_shape("Where do I keep my sneakers?"), "where")
        self.assertEqual(SK.answer_shape("How much did I pay?"), "money")


class ChainTest(unittest.TestCase):
    KEY = SK.key_stems("Where do I keep my old sneakers?")

    def make(self):
        idx = SK.StateIndex()
        idx.add_hits([
            hit("d0", 10, "I keep my old sneakers under my bed for storage."),
            hit("d1", 20, "I moved my old sneakers into a shoe rack in my closet."),
            hit("d2", 30, "My old sneakers are still in the shoe rack, now by the door."),
        ], doc_dates=DATES, shape="where", key=self.KEY)
        return idx

    def test_chain_is_append_only_and_linked_oldest_first(self):
        idx = self.make()
        n = len(idx.mentions)
        chain = idx.reindex(self.KEY)
        self.assertEqual(len(idx.mentions), n)        # nothing removed
        self.assertEqual([m["mention_time"] for m in chain],
                         ["2023-01-10", "2023-03-05", "2023-07-20"])
        self.assertEqual(chain[0]["superseded_by"], chain[1]["id"])
        self.assertEqual(chain[1]["supersedes"], chain[0]["id"])
        self.assertEqual(chain[0]["valid_from"], "2023-01-10")
        self.assertEqual(chain[0]["valid_to"], "2023-03-05")
        self.assertIsNone(chain[-1]["valid_to"])
        self.assertEqual(chain[0]["conflicts"], [])

    def test_latest_valid_is_current(self):
        idx = self.make()
        res = idx.resolve(self.KEY, intent="current")
        self.assertIn("shoe rack", res["selected"]["text"])
        self.assertTrue(res["conflict"])

    def test_previous_is_the_value_before_current(self):
        idx = self.make()
        res = idx.resolve(self.KEY, intent="previous")
        self.assertIn("shoe rack", res["selected"]["text"])

    def test_initial_is_the_first_value(self):
        idx = self.make()
        res = idx.resolve(self.KEY, intent="initial")
        self.assertIn("under my bed", res["selected"]["text"])

    def test_as_of_excludes_future_updates(self):
        idx = self.make()
        res = idx.resolve(self.KEY, intent="as_of", as_of="2023-04-01")
        self.assertIn("shoe rack", res["selected"]["text"])
        self.assertNotIn("by the door", res["selected"]["text"])

    def test_event_time_beats_mention_time(self):
        # A later session talking about an OLD event: the event time is the
        # date in the sentence, so it must sort before the newer event even
        # though it was said later.
        idx = SK.StateIndex()
        idx.add_hits([
            hit("d0", 1, "In 2021 I ran my personal best time of 30:00."),
            hit("d1", 2, "I ran my personal best time of 28:00 in 2022."),
            hit("d2", 3, "Talking about my personal best time: back in 2020 it was 32:00."),
        ], doc_dates=DATES, shape="duration", key={"personal", "best", "time"})
        chain = idx.reindex({"personal", "best", "time"})
        self.assertEqual([m["event_time"] for m in chain],
                         ["2020-01-01", "2021-01-01", "2022-01-01"])
        res = idx.resolve({"personal", "best", "time"}, intent="current")
        self.assertIn("28:00", res["selected"]["text"])

    def test_same_time_tie_breaks_on_value_then_confidence(self):
        idx = SK.StateIndex()
        # same session, same attribute: a mention that puts the asked value
        # next to the key wins, then the more confident one.
        idx.add_hits([
            hit("d0", 1, "My best time is a thing I care about.", score=9.0),
            hit("d0", 2, "My best time was 25:50 at the 5K.", score=2.0),
            hit("d0", 3, "My best time of 24:10 was unofficial.", score=5.0),
        ], doc_dates=DATES, shape="duration", key={"best", "time"})
        res = idx.resolve({"best", "time"}, intent="current")
        self.assertIn("24:10", res["selected"]["text"])

    def test_event_count_is_not_a_state_question(self):
        self.assertFalse(SK.is_state_question(
            "How many concerts did I attend in 2022?"))
        self.assertFalse(SK.is_state_question(
            "How many days between my trip to Paris and my trip to Rome?"))
        self.assertTrue(SK.is_state_question(
            "How many bikes do I currently own?"))
        self.assertTrue(SK.is_state_question(
            "How many pages have I read so far?"))
        self.assertTrue(SK.is_state_question(
            "What was my personal best time in the charity 5K run?"))
        self.assertTrue(SK.is_state_question(
            "What day of the week do I take a cocktail-making class?"))
        self.assertFalse(SK.is_state_question(
            "How many concerts did I attend in 2022?"))

    def test_one_session_is_not_a_history(self):
        # several statements in one session are one conversation: their
        # event dates may differ (a sentence names an old year) but there is
        # no update sequence to reorder.
        idx = SK.StateIndex()
        idx.add_hits([
            hit("d0", 1, "My last name was Johnson before the change."),
            hit("d0", 2, "The credit report from 2019 still has my old name."),
        ], doc_dates={"d0": DATES["d0"]}, shape="other",
            key={"last", "name"})
        res = idx.resolve({"last", "name"}, intent="previous")
        self.assertFalse(res["conflict"])

    def test_owner_scope(self):
        idx = SK.StateIndex()
        idx.add_hits([hit("d0", 1, "My best time was 25:50.")], doc_dates=DATES,
                     owner="alice", shape="duration", key={"best", "time"})
        idx.add_hits([hit("d1", 1, "My best time was 30:00.")], doc_dates=DATES,
                     owner="bob", shape="duration", key={"best", "time"})
        res = idx.resolve({"best", "time"}, owner="alice", intent="current")
        self.assertIn("25:50", res["selected"]["text"])
        self.assertEqual(len(res["chain"]), 1)


class FakeRust:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search_hits(self, query, k=10, doc_ids=None):
        self.calls.append((query, k, doc_ids))
        return list(self.hits)


def pkg_with(*rows):
    return {"evidence": [dict(r) for r in rows],
            "verification": {"dropped_by_budget": 0}}


def ev(doc, start, text):
    return {"doc_id": doc, "version": 1, "start": start,
            "end": start + len(text), "section": "%s > %d" % (doc, start),
            "excerpt": text, "score": 1.0}


class IntegrationTest(unittest.TestCase):
    def test_selected_moves_first_and_stale_is_dropped(self):
        rust = FakeRust([
            hit("d0", 10, "I keep my old sneakers under my bed."),
            hit("d1", 20, "I keep my old sneakers in a shoe rack in my closet."),
        ])
        old = ev("d0", 10, "I keep my old sneakers under my bed.")
        other = ev("d9", 1, "The weather was nice that week.")
        pkg = pkg_with(old, other)
        out = SK.rank_package("Where do I currently keep my old sneakers?",
                              rust, pkg, doc_dates=DATES,
                              budget=32768, k=20)
        texts = [e["excerpt"] for e in out["evidence"]]
        self.assertEqual(texts[0], "I keep my old sneakers in a shoe rack in my closet.")
        self.assertNotIn("under my bed", " ".join(texts))
        self.assertIn("The weather was nice", " ".join(texts))
        self.assertTrue((out["verification"] or {}).get("state", {}).get("conflict"))

    def test_no_conflict_is_a_no_op(self):
        rust = FakeRust([hit("d0", 10, "My favorite color is blue.")])
        pkg = pkg_with(ev("d0", 10, "My favorite color is blue."))
        before = [e["excerpt"] for e in pkg["evidence"]]
        out = SK.rank_package("What is my favorite color?",
                              rust, pkg, doc_dates=DATES, k=20)
        self.assertEqual([e["excerpt"] for e in out["evidence"]], before)
        self.assertNotIn("state", out["verification"])

    def test_organ_failure_keeps_package(self):
        class Bad:
            def search_hits(self, *a, **k):
                raise RuntimeError("daemon gone")
        pkg = pkg_with(ev("d0", 10, "x"))
        out = SK.rank_package("Where do I keep my old sneakers?",
                              Bad(), pkg, doc_dates=DATES, k=20)
        self.assertEqual(out, pkg)

    def test_disabled_is_a_no_op(self):
        rust = FakeRust([hit("d0", 10, "old sneakers under my bed"),
                         hit("d1", 20, "old sneakers in a shoe rack")])
        pkg = pkg_with(ev("d0", 10, "old sneakers under my bed"))
        out = SK.rank_package("Where do I keep my old sneakers?", rust, pkg,
                              doc_dates=DATES, k=20, enabled=False)
        self.assertEqual(out, pkg)
        self.assertEqual(rust.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
