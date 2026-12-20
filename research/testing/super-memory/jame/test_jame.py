#!/usr/bin/env python3
"""Unit tests for the JAME evaluator (no model, no data files needed)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jame as J  # noqa: E402


class TestRSPI(unittest.TestCase):
    def test_reproduces_finding_row(self):
        lo, hi = J.rspi_interval(400, 241, 60 / 400)
        self.assertAlmostEqual(lo, 0.5324, places=4)
        self.assertAlmostEqual(hi, 0.7088, places=4)
        self.assertAlmostEqual(hi - lo, 0.1765, places=4)

    def test_plus_eight_points_not_certified(self):
        ok, _, _ = J.certified_improvement(400, 241 + 32, 400, 241, 0.15)
        self.assertFalse(ok)

    def test_contains_truth_under_any_contamination_assignment(self):
        rng = random.Random(0)
        n, d, clean_rate = 100, 15, 0.55
        clean_n = n - d
        clean_passes = round(clean_rate * clean_n)
        truth = clean_passes / clean_n
        for _ in range(200):
            contaminated_passes = rng.randrange(d + 1)
            observed = clean_passes + contaminated_passes
            lo, hi = J.rspi_interval(n, observed, d / n)
            self.assertLessEqual(lo - 1e-12, truth)
            self.assertLessEqual(truth, hi + 1e-12)

    def test_width_bound(self):
        lo, hi = J.rspi_interval(113, 64, 0.15)
        self.assertAlmostEqual(hi - lo, 0.1771, places=4)  # ceil(16.95)=17

    def test_min_delta_above_point_zero_four(self):
        # a 3-4 point improvement can never clear 15% contamination
        for base_n, base_p in ((17, 8), (19, 4), (20, 16), (113, 59)):
            self.assertGreater(
                J.min_certifiable_delta(base_n, base_p, 20, 0.15), 0.04)


class TestIntervals(unittest.TestCase):
    def test_wilson_edges_and_containment(self):
        self.assertEqual(J.wilson(0, 10)[0], 0.0)
        self.assertAlmostEqual(J.wilson(10, 10)[1], 1.0)
        for k, n in ((0, 10), (3, 10), (5, 10), (10, 10)):
            lo, hi = J.wilson(k, n)
            self.assertLessEqual(lo, k / n)
            self.assertGreaterEqual(hi, k / n)

    def test_judge_error_bound_zero_flips(self):
        labels = {"q%d" % i: "yes" for i in range(30)}
        got = J.judge_error_bound(labels, dict(labels))
        self.assertEqual(got["flips"], 0)
        self.assertAlmostEqual(got["upper"], 0.095, places=3)

    def test_judge_error_bound_grows_with_flips(self):
        a = {"q%d" % i: "yes" for i in range(30)}
        b = dict(a)
        b["q0"] = "no"
        one = J.judge_error_bound(a, b)["upper"]
        self.assertGreater(one, 0.14)
        self.assertLess(one, 0.16)
        b["q1"] = "no"
        self.assertGreater(J.judge_error_bound(a, b)["upper"], one)

    def test_beta_cdf(self):
        self.assertAlmostEqual(J._betainc(2, 2, 0.5), 0.5, places=12)
        self.assertAlmostEqual(J._betainc(1, 1, 0.3), 0.3, places=12)
        self.assertAlmostEqual(J.beta_ppf(0.5, 2, 2), 0.5, places=6)


class TestEquivalence(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(J.equivalence_tier("29 days", "29 days")[0], "T0")
        self.assertEqual(J.equivalence_tier("two", "2")[0], "T1")
        self.assertEqual(
            J.equivalence_tier("banana", "a blue car")[0], "T3")

    def test_answer_tier_uses_judge_only_on_residual(self):
        row = {"pred": "banana", "gold": "a blue car", "indep_label": "yes"}
        self.assertEqual(J.answer_tier(row)[0], "T2")
        row["indep_label"] = "no"
        self.assertEqual(J.answer_tier(row)[0], "T3")
        row = {"pred": "29 days", "gold": "29 days", "indep_label": "no"}
        self.assertEqual(J.answer_tier(row)[0], "T0")


class TestState(unittest.TestCase):
    def test_fact_groups_list(self):
        groups = J.fact_groups({"gold": "apples, bread, and milk",
                                "type": "multi-session"})
        self.assertEqual(groups, [["apples"], ["bread"], ["milk"]])

    def test_fact_groups_alternatives(self):
        groups = J.fact_groups({
            "gold": "29 days. 30 days (including the last day) is also "
                    "acceptable.",
            "type": "temporal-reasoning"})
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)

    def test_fact_groups_numeric_commas_not_a_list(self):
        groups = J.fact_groups({"gold": "1,300", "type": "knowledge-update"})
        self.assertEqual(groups, [["1,300"]])

    def test_fact_score_exact_and_partial(self):
        self.assertEqual(J.fact_score("I run three times a week", "three "
                                      "times a week"), 1.0)
        partial = J.fact_score(
            "the kitchen faucet and the bathroom sink were replaced",
            "kitchen faucet bathroom sink living room lamp")
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)
        self.assertEqual(J.fact_score("", "anything"), 0.0)

    def test_value_aspect_unknown_without_state(self):
        self.assertIsNone(J.value_aspect({"gold": "x", "result": {}}))


class TestBootstrapAndRanking(unittest.TestCase):
    def test_bootstrap_gap_sign(self):
        rows = [{"pred": "alpha", "gold": "alpha", "I": 0.0, "type": "t"}
                for _ in range(20)]
        got = J.bootstrap_gap(rows, random.Random(0), reps=200)
        self.assertEqual(got["gap1"], 1.0)
        self.assertEqual(got["sign"], "positive")
        self.assertEqual(got["sign_stability"], 1.0)

    def test_inversions(self):
        self.assertEqual(J.inversions(list("abcd"), list("abcd")), 0)
        self.assertEqual(J.inversions(list("abcd"), list("dcba")), 6)


if __name__ == "__main__":
    unittest.main()
