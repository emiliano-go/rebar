"""Pure tests for the HaluEval pairwise / OOD-prior NLI scoring helpers."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "multibench"))

from nli_scoring import (apply_prior, containment_score, decide, fit_prior,
                         is_short_answer, pair_support, pairwise_outcomes,
                         pairwise_summary, three_class_metrics)


class TestContainment(unittest.TestCase):
    def test_short_answer_containment(self):
        evidence = "The Oberoi family is a hotel company headquartered in Delhi."
        self.assertEqual(containment_score("Delhi", evidence), 1.0)
        self.assertLess(containment_score("Mumbai", evidence), 1.0)

    def test_short_detection(self):
        self.assertTrue(is_short_answer("Delhi"))
        self.assertTrue(is_short_answer("President Richard Nixon"))
        self.assertFalse(is_short_answer(
            "The Oberoi family's hotel company is based in Mumbai."))

    def test_containment_ranks_short_answers_first(self):
        contained = pair_support((0.05, 0.5, 0.45), 1.0, short=True)
        not_contained = pair_support((0.4, 0.1, 0.5), 0.2, short=True)
        self.assertGreater(contained, not_contained)


class TestPairwise(unittest.TestCase):
    def test_pairwise_outcomes(self):
        rows = [
            {"pair_id": "a", "gold_hallucinated": 0, "support": (1, 0.2)},
            {"pair_id": "a", "gold_hallucinated": 1, "support": (0, 0.1)},
            {"pair_id": "b", "gold_hallucinated": 0, "support": (0, 0.3)},
            {"pair_id": "b", "gold_hallucinated": 1, "support": (0, 0.5)},
            {"pair_id": "c", "gold_hallucinated": 0, "support": (0, 0.2)},
            {"pair_id": "c", "gold_hallucinated": 1, "support": (0, 0.2)},
        ]
        self.assertEqual(pairwise_outcomes(rows), [1.0, 0.0, 0.5])
        summary = pairwise_summary(pairwise_outcomes(rows))
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["ties"], 1)


class TestCalibration(unittest.TestCase):
    def test_identity_prior_is_identity(self):
        probs = (0.1, 0.3, 0.6)
        out = apply_prior(probs)
        for a, b in zip(out, probs):
            self.assertAlmostEqual(a, b, places=6)

    def test_prior_reweights_and_normalizes(self):
        out = apply_prior((0.1, 0.3, 0.6), {"w_ent": 2.0})
        self.assertGreater(out[0], 0.1)
        self.assertAlmostEqual(sum(out), 1.0, places=6)

    def test_abstain_guard_demotes_weak_entailment(self):
        params = {"entail_margin": 0.2}
        label, abstained = decide((0.4, 0.35, 0.25), params)
        self.assertEqual(label, "neutral")
        self.assertTrue(abstained)
        label2, abstained2 = decide((0.8, 0.1, 0.1), params)
        self.assertEqual(label2, "entailment")
        self.assertFalse(abstained2)

    def test_fit_prior_respects_false_entailment_cap(self):
        rows = []
        # entailment golds are usually neutral-scored; contradiction golds are clear.
        for i in range(20):
            rows.append({"gold": "entailment", "probs": [0.15, 0.1, 0.75]})
            rows.append({"gold": "neutral", "probs": [0.15, 0.1, 0.75]})
            rows.append({"gold": "contradiction", "probs": [0.05, 0.8, 0.15]})
        params, metrics = fit_prior(rows, max_false_entailment=0.05)
        self.assertLessEqual(metrics["false_entailment_rate"], 0.05)
        self.assertIn("w_ent", params)
        self.assertIn("entail_margin", params)

    def test_three_class_metrics_shape(self):
        m = three_class_metrics(["entailment", "neutral", "contradiction"],
                                ["neutral", "neutral", "contradiction"])
        self.assertEqual(m["n"], 3)
        self.assertAlmostEqual(m["accuracy"], 2 / 3, places=3)
        self.assertIn("false_entailment_rate", m)
        self.assertEqual(m["entailment_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
