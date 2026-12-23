"""Tests for the opt-in set-level shortlist lever (no BFCL runner needed).

The lever is only allowed to reorder the names the neural shortlist already
kept, plus at most one strongly-supported addition; these tests pin that
contract with a fake selector, so they run without bfcl_eval or a model.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import bfcl_toolset as ts  # noqa: E402


class _FakeSelector:
    def __init__(self, order, scores=None):
        self.order = order
        self.scores = scores or {t: -float(i) for i, t in enumerate(order)}
        self.ranked = []

    def intern_spec(self, spec):
        return int(spec)

    def rank(self, q, menu, k=4, beam=8):
        self.ranked = [(t, self.scores.get(t, -100.0)) for t in self.order
                       if t in menu]
        return self.ranked


class ToolsetLeverTest(unittest.TestCase):
    def setUp(self):
        ts._reset_stats()
        ts._TRIED = True
        ts._SELECTOR = None

    def tearDown(self):
        ts._TRIED = False
        ts._SELECTOR = None

    def _use(self, selector, k=2):
        ts._SELECTOR = selector
        ts._shortlist_k = lambda category: k

    def test_disabled_keeps_the_shortlist(self):
        specs = {"a": 0, "b": 1}
        self.assertEqual(ts._toolset_shortlist("q", specs, "multiple", ["a"]), ["a"])
        self.assertEqual(ts._stats()["attempts"], 0)

    def test_reorder_keeps_every_name(self):
        self._use(_FakeSelector([1, 0, 2]))
        specs = {"a": 0, "b": 1, "c": 2}
        out = ts._toolset_shortlist("q", specs, "multiple", ["a", "b"])
        self.assertEqual(sorted(out), ["a", "b"])
        self.assertEqual(out, ["b", "a"])
        self.assertEqual(ts._stats()["reordered"], 1)

    def test_extension_needs_a_score_above_every_kept_tool(self):
        self._use(_FakeSelector([2, 0, 1], scores={2: 5.0, 0: 1.0, 1: 0.5}))
        specs = {"a": 0, "b": 1, "c": 2}
        out = ts._toolset_shortlist("q", specs, "parallel", ["a"])
        self.assertEqual(out, ["a", "c"])
        self.assertEqual(ts._stats()["expanded"], 1)

    def test_no_extension_for_single_call_categories(self):
        self._use(_FakeSelector([2, 0, 1], scores={2: 5.0, 0: 1.0, 1: 0.5}))
        specs = {"a": 0, "b": 1, "c": 2}
        out = ts._toolset_shortlist("q", specs, "simple", ["a"])
        self.assertEqual(out, ["a"])
        self.assertEqual(ts._stats()["expanded"], 0)

    def test_failure_is_counted_and_changes_nothing(self):
        class Boom:
            def intern_spec(self, spec):
                raise RuntimeError("boom")

        self._use(Boom())
        specs = {"a": 0}
        self.assertEqual(ts._toolset_shortlist("q", specs, "multiple", ["a"]), ["a"])
        self.assertEqual(ts._stats()["failures"], 1)
        self.assertTrue(any(r.startswith("RuntimeError")
                            for r in ts._stats()["reasons"]))


if __name__ == "__main__":
    unittest.main()
