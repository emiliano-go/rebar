#!/usr/bin/env python3
"""Gates for the multi-view answer generator.

Pure Python: a small fake archive (a virtual document plus a section table)
is enough for the turn reader, the ledger sidecar and the state chain, so a
failure names a rule - demand typing, dedupe, authority, admission - rather
than a tool-server round trip.  No Rust organ and no network are needed.
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from organ.consumer import multiview as MV  # noqa: E402
from organ.consumer.ledger import LedgerIndex  # noqa: E402

TEXT = (
    "## 1 User (2023/01/10 09:00)\n"
    "I bought a road bike for $800.\n"
    "## 2 Assistant (2023/01/10 09:01)\n"
    "Nice ride - keep the receipt.\n"
    "## 3 User (2023/03/05 09:00)\n"
    "I bought another road bike for $200.\n"
    "## 4 User (2023/07/20 09:00)\n"
    "I currently have two bikes.\n"
)


def fake_ctx(text=TEXT):
    """A context shaped like an ingest: virtual doc, section table, ledger."""
    raw = text.encode("latin-1")
    spans, sections = [], []
    pos = 0
    for block in text.split("## ")[1:]:
        body = "## " + block
        start, end = pos, pos + len(body)
        head = block.split("\n", 1)[0]
        spans.append((start, end, "s0.md"))
        sections.append({"file": "s0.md", "start": start, "end": end,
                         "section": "Session s0 > %s" % head})
        pos = end
    ctx = {"doc": raw, "spans": spans, "sections": sections,
           "dialogue_turns": len(sections), "owner": "default"}
    led = LedgerIndex()
    led.add_document("s0.md", text)
    ctx["ledger"] = led
    return ctx


class SettingsTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(MV.ENV, None)

    def test_off_by_default_and_explicit_off(self):
        os.environ.pop(MV.ENV, None)
        self.assertFalse(MV.enabled())
        for raw in ("0", "off", "none"):
            os.environ[MV.ENV] = raw
            self.assertFalse(MV.enabled(), raw)

    def test_on_enables_all_views(self):
        os.environ[MV.ENV] = "1"
        self.assertEqual(MV.settings()["views"], frozenset(MV.DEFAULT_VIEWS))

    def test_all_enables_every_view(self):
        os.environ[MV.ENV] = "all"
        self.assertEqual(MV.settings()["views"], frozenset(MV.VIEWS))

    def test_named_and_removed_views(self):
        os.environ[MV.ENV] = "aggregate,-span,ledger"
        views = MV.settings()["views"]
        self.assertIn("aggregate", views)
        self.assertIn("ledger", views)
        self.assertNotIn("span", views)

    def test_only_grammar_starts_from_empty(self):
        os.environ[MV.ENV] = "only:aggregate"
        self.assertEqual(MV.settings()["views"], frozenset({"aggregate"}))

    def test_unknown_word_is_ignored_not_fatal(self):
        os.environ[MV.ENV] = "aggregate,bogus"
        self.assertTrue(MV.enabled())
        self.assertIn("aggregate", MV.settings()["views"])


class TypingTest(unittest.TestCase):
    def test_count_and_sum_demands(self):
        self.assertIn("count", MV.demands("How many weddings did I attend?"))
        total = MV.demands("What is the total amount I spent on bikes?")
        self.assertTrue(total & {"sum", "aggregate"})

    def test_state_and_latest_demands(self):
        dem = MV.demands("How many bikes do I currently have?")
        self.assertTrue(dem & {"state", "latest"})

    def test_order_and_temporal_demands(self):
        dem = MV.demands("Which did I start first, the Ferrari or the plane?")
        self.assertIn("order", dem)
        dem = MV.demands("How many days between the move and the new job?")
        self.assertIn("date", dem)

    def test_intersection_demand(self):
        self.assertIn("intersection",
                      MV.demands("Which book did I read in both March and April?"))

    def test_preference_demand(self):
        self.assertIn("preference",
                      MV.demands("What should I look for in a new coffee grinder?"))


class ValueTest(unittest.TestCase):
    def test_key_folds_articles_and_number_words(self):
        self.assertEqual(MV._key("The two bikes"), MV._key("2 bikes"))

    def test_norm_strips_punctuation(self):
        self.assertEqual(MV._norm("  8 days. "), "8 days")

    def test_echo_is_rejected(self):
        q = "How many bikes do I have?"
        self.assertTrue(MV._echo(q, q))
        self.assertFalse(MV._echo("2 bikes", q))

    def test_list_items_quoted_first(self):
        items = MV._list_items("I suggested 'alpha', 'beta' and 'gamma'.")
        self.assertEqual(items, ["alpha", "beta", "gamma"])

    def test_surface_value_keeps_the_archive_number_word(self):
        self.assertEqual(MV._surface_value("3", "I have three bikes"),
                         "three")
        self.assertEqual(MV._surface_value("1000", "the total was 1000"),
                         "1000")

    def test_support_text_matches_stated_numbers(self):
        turns = [{"text": "I bought a road bike for $800."},
                 {"text": "Unrelated."}]
        self.assertEqual(len(MV._support_text("800 dollars", turns)), 1)


class TurnsTest(unittest.TestCase):
    def test_archive_turns_from_section_table(self):
        turns = MV.archive_turns(fake_ctx())
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0]["speaker"], "user")
        self.assertEqual(turns[1]["speaker"], "assistant")
        self.assertEqual(str(turns[0]["date"]), "(2023, 1, 10)")
        self.assertIn("2023/01/10", turns[0]["date_text"])

    def test_archive_turns_cached_once(self):
        ctx = fake_ctx()
        first = MV.archive_turns(ctx)
        second = MV.archive_turns(ctx)
        self.assertIs(first, second)


class LedgerViewTest(unittest.TestCase):
    def pool(self, q):
        ctx = fake_ctx()
        return MV._view_ledger(q, None, ctx, None)

    def test_sum_view_computes_total(self):
        cands = self.pool("How much did I spend on road bikes in total?")
        values = " ".join(c.value for c in cands)
        self.assertIn("1000", values)

    def test_count_view_counts_distinct_events(self):
        cands = self.pool("How many road bikes did I buy?")
        self.assertTrue(cands, "no ledger candidate for a count question")
        self.assertTrue(any(c.slots & {"count", "aggregate"} for c in cands))

    def test_no_terms_no_candidates(self):
        ctx = fake_ctx()
        self.assertEqual(MV._view_ledger("what?", None, ctx, None), [])


class StateViewTest(unittest.TestCase):
    def test_latest_value_wins_the_chain(self):
        ctx = fake_ctx()
        cands = MV._view_state("How many bikes do I currently have?",
                               None, ctx, None)
        self.assertTrue(cands, "state view produced nothing")
        self.assertTrue(any("two" in c.value.lower()
                            or "2" in c.value for c in cands),
                        [c.value for c in cands])

    def test_non_state_question_abstains(self):
        ctx = fake_ctx()
        self.assertEqual(MV._view_state("How many road bikes did I buy?",
                                        None, ctx, None), [])


class ElapsedViewTest(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.get("REBAR_BASE_DATE")
        os.environ["REBAR_BASE_DATE"] = "2023-02-10"

    def tearDown(self):
        if self.old is None:
            os.environ.pop("REBAR_BASE_DATE", None)
        else:
            os.environ["REBAR_BASE_DATE"] = self.old

    def test_days_ago_is_one_interval(self):
        cands = MV._view_elapsed("How many days ago did I buy the road bike?",
                                 None, fake_ctx(), None)
        self.assertEqual([c.value for c in cands], ["31 days"])

    def test_unit_follows_the_question(self):
        cands = MV._view_elapsed("How many weeks ago did I buy the road bike?",
                                 None, fake_ctx(), None)
        self.assertEqual([c.value for c in cands], ["4.4 weeks"])

    def test_unrelated_question_abstains(self):
        self.assertEqual(MV._view_elapsed("How many bikes do I own?", None,
                                          fake_ctx(), None), [])


class SelectionTest(unittest.TestCase):
    def _pool(self, base, cands, q="How many bikes do I have?"):
        pool = MV.Pool(base=base)
        pool.candidates = MV._dedupe(cands)
        return pool

    def test_base_kept_when_no_challenger(self):
        base = ("answer", "2 bikes", ("I have two bikes.", "s0.md"))
        pool = self._pool(base, [])
        self.assertEqual(MV.select(pool, "How many bikes do I have?", {}),
                         base)

    def test_abstention_is_replaced_by_admitted_candidate(self):
        base = ("abstain", "no record", None)
        cand = MV._mk("3", "aggregate", ("three events", "s0.md"),
                      slots={"count", "aggregate"})
        cand.ok = True
        pool = self._pool(base, [cand])
        got = MV.select(pool, "How many bikes did I buy?", {})
        self.assertEqual(got[0], "answer")
        self.assertEqual(got[1], "3")

    def test_answer_needs_strictly_more_authority(self):
        base = ("answer", "2", ("stated", "s0.md"))
        equal = MV._mk("3", "role", ("three", "s0.md"), slots={"count"})
        equal.ok = True
        pool = self._pool(base, [equal])
        self.assertEqual(MV.select(pool, "How many bikes do I have?",
                                   {})[1], "2")
        strong = MV._mk("3", "aggregate", ("three", "s0.md"),
                        slots={"count", "aggregate"})
        strong.ok = True
        strong.detail.update({"op": "sum", "complete": True})
        pool = self._pool(base, [strong])
        self.assertEqual(MV.select(pool, "How many bikes do I have?",
                                   {})[1], "3")

    def test_aggregate_is_vetoed_when_consensus_disagrees(self):
        base = ("answer", "2", ("window", "s0.md"))
        agg = MV._mk("5", "aggregate", ("whole archive", "s0.md"),
                     slots={"count", "aggregate"},
                     detail={"op": "count", "complete": True})
        agg.ok = True
        pool = self._pool(base, [agg])
        pool.views = {"consensus": 0}
        self.assertEqual(MV.select(pool, "How many bikes did I buy?", {})[1],
                         "2")
        pool.views = {"consensus": 1}
        self.assertEqual(MV.select(pool, "How many bikes did I buy?", {})[1],
                         "5")

    def test_unadmitted_candidate_never_wins(self):
        base = ("abstain", "no record", None)
        cand = MV._mk("9", "aggregate", ("guess", "s0.md"), slots={"count"})
        cand.ok = False
        pool = self._pool(base, [cand])
        self.assertEqual(MV.select(pool, "How many bikes do I have?",
                                   {})[0], "abstain")

    def test_non_computed_view_cannot_override_an_answer(self):
        base = ("answer", "Admon", ("turn", "s0.md"))
        cand = MV._mk("8 am - 4 pm", "role", ("shift", "s0.md"),
                      slots={"role", "any"})
        cand.ok = True
        pool = self._pool(base, [cand],
                          q="What was Admon's rotation on Sunday?")
        self.assertEqual(MV.select(pool, "What was Admon's rotation on Sunday?",
                                   {})[1], "Admon")

    def test_computed_view_can_override_an_answer(self):
        base = ("answer", "2", ("window", "s0.md"))
        cand = MV._mk("5", "aggregate", ("whole archive", "s0.md"),
                      slots={"count", "aggregate"},
                      detail={"op": "sum", "complete": True})
        cand.ok = True
        pool = self._pool(base, [cand])
        self.assertEqual(MV.select(pool, "How many bikes did I buy?",
                                   {})[1], "5")

    def test_dedupe_merges_agreement(self):
        a = MV._mk("2 bikes", "reader", ("x", "s0.md"), slots={"count"})
        b = MV._mk("2 bikes", "aggregate", ("y", "s0.md"), slots={"sum"})
        b.support = 3
        merged = MV._dedupe([a, b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].authority, 5)
        self.assertGreaterEqual(merged[0].support, 0)
        self.assertTrue({"count", "sum"} <= set(merged[0].slots))


class PoolTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(MV.ENV, None)

    def test_disabled_returns_base(self):
        os.environ.pop(MV.ENV, None)
        base = ("answer", "x", None)
        self.assertEqual(MV.maybe_answer("q", None, {}, base), base)

    def test_disabled_pool_is_empty(self):
        os.environ.pop(MV.ENV, None)
        pool = MV.build_pool("q", None, {}, ("abstain", "", None))
        self.assertEqual(pool.candidates, [])
        self.assertEqual(pool.reason, "disabled")

    def test_aggregate_pool_overrides_abstention(self):
        os.environ[MV.ENV] = "only:aggregate"
        ctx = fake_ctx()
        pool = MV.build_pool("How many road bikes did I buy?", None, ctx,
                             ("abstain", "", None))
        values = [c.value for c in pool.candidates if c.view == "aggregate"]
        self.assertIn("2", values)
        got = MV.maybe_answer("How many road bikes did I buy?", None, ctx,
                              ("abstain", "", None))
        self.assertEqual(got[0], "answer")

    def test_consensus_needs_the_two_computations_to_agree(self):
        os.environ[MV.ENV] = "only:consensus"
        ctx = fake_ctx()
        pool = MV.build_pool("How many road bikes did I buy?", None, ctx,
                             ("abstain", "", None))
        self.assertEqual([c.value for c in pool.candidates], ["2"])
        pool = MV.build_pool("How much did I spend on road bikes in total?",
                             None, ctx, ("abstain", "", None))
        self.assertEqual([c.value for c in pool.candidates], ["$1,000"])

    def test_enabled_without_archive_keeps_base(self):
        os.environ[MV.ENV] = "1"
        base = ("answer", "two bikes", None)
        got = MV.maybe_answer("How many bikes do I have?", None, {}, base)
        self.assertEqual(got, base)


class TeachingTest(unittest.TestCase):
    def test_teaching_and_confirmation_shapes(self):
        for q in ("remember that my sister is Maria",
                  "Remember that my favorite color is blue.",
                  "note that the meeting moved",
                  "keep in mind that the door is locked",
                  "yes", "OK.", "confirm"):
            self.assertTrue(MV.is_teaching(q), q)

    def test_real_questions_are_not_teaching(self):
        for q in ("How many bikes do I have?",
                  "Where did I go on my most recent family trip?",
                  "What did you suggest for my sciatica?",
                  "Did I remember to buy milk?",
                  "yes or no: did I buy the road bike?"):
            self.assertFalse(MV.is_teaching(q), q)

    def tearDown(self):
        os.environ.pop(MV.ENV, None)

    def test_teaching_skips_every_view(self):
        os.environ[MV.ENV] = "1"
        ctx = fake_ctx()
        base = ("answer", "noted", None)
        got = MV.maybe_answer("remember that my sister is Maria", None, ctx,
                              base)
        self.assertEqual(got, base)
        self.assertNotIn("_multiview_trace", ctx)

    def test_question_still_runs_views(self):
        os.environ[MV.ENV] = "only:aggregate"
        ctx = fake_ctx()
        MV.maybe_answer("How many road bikes did I buy?", None, ctx,
                        ("abstain", "", None))
        self.assertIn("_multiview_trace", ctx)


class CorroborationTest(unittest.TestCase):
    def _pool(self, base, cands):
        pool = MV.Pool(base=base)
        pool.candidates = MV._dedupe(cands)
        return pool

    def test_dedupe_unions_the_views_that_agree(self):
        a = MV._mk("2 bikes", "reader", slots={"count"})
        b = MV._mk("2 bikes", "aggregate", slots={"sum"})
        merged = MV._dedupe([a, b])
        self.assertEqual(merged[0].views, frozenset({"reader", "aggregate"}))

    def test_rejected_single_reading_cannot_override(self):
        base = ("answer", "2", ("stated", "s0.md"))
        cand = MV._mk("5", "aggregate", slots={"count", "aggregate"},
                      detail={"op": "sum"})
        cand.ok = True
        cand.verdict = "reject"
        pool = self._pool(base, [cand])
        self.assertEqual(MV.select(pool, "How many bikes did I buy?",
                                   {})[1], "2")

    def test_corroborated_candidate_can_override(self):
        base = ("answer", "2", ("stated", "s0.md"))
        cand = MV._mk("5", "synthesis", slots={"count"},
                      detail={"derived": True})
        cand.ok = True
        cand.views = frozenset({"synthesis", "ledger"})
        pool = self._pool(base, [cand])
        self.assertEqual(MV.select(pool, "How many bikes did I buy?",
                                   {})[1], "5")

    def test_wrong_shaped_base_is_replaced_by_right_type(self):
        q = "How many days between the move and the new job?"
        base = ("answer", "around the corner somewhere", ("window", "s0.md"))
        cand = MV._mk("14 days", "synthesis", slots={"date", "temporal"},
                      detail={"derived": True})
        cand.ok = True
        pool = self._pool(base, [cand])
        self.assertEqual(MV.select(pool, q, {})[1], "14 days")


class LatencyTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(MV.ENV, None)

    def test_aggregate_is_computed_once_per_question(self):
        os.environ[MV.ENV] = "aggregate,consensus"
        ctx = fake_ctx()
        q = "How many road bikes did I buy?"
        MV.build_pool(q, None, ctx, ("abstain", "", None))
        self.assertEqual(list(ctx.get("_mv_aggregate") or {}), [q])

    def test_trace_carries_per_view_timing(self):
        os.environ[MV.ENV] = "only:aggregate"
        ctx = fake_ctx()
        MV.maybe_answer("How many road bikes did I buy?", None, ctx,
                        ("abstain", "", None))
        trace = ctx["_multiview_trace"]
        self.assertIn("aggregate", trace["timing_ms"])
        self.assertGreaterEqual(trace["total_ms"], 0)

    def test_pool_is_deterministic(self):
        os.environ[MV.ENV] = "1"
        q = "How much did I spend on road bikes in total?"
        first = MV.build_pool(q, None, fake_ctx(), ("abstain", "", None))
        second = MV.build_pool(q, None, fake_ctx(), ("abstain", "", None))
        for pool in (first, second):
            pool.timing = {}  # wall time is the one field that may differ
        self.assertEqual(json.dumps(first.trace(), sort_keys=True),
                         json.dumps(second.trace(), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
