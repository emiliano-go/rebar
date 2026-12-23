"""FEVER pair direction: claim must be the hypothesis, evidence the premise."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "multibench"))

from prepare_data import canonical_fever_row


class TestFeverPairDirection(unittest.TestCase):
    def test_claim_and_evidence_are_swapped(self):
        row = {
            "cid": 7,
            "premise": "Colin Kaepernick became a starting quarterback.",
            "hypothesis": "Kaepernick started for the 49ers after Alex Smith.",
            "fever_gold_label": "SUPPORTS",
        }
        out = canonical_fever_row(row)
        self.assertEqual(out["premise"], row["hypothesis"])
        self.assertEqual(out["hypothesis"], row["premise"])
        self.assertEqual(out["id"], "7")
        self.assertEqual(out["label"], "entailment")

    def test_fever_labels_map_to_three_classes(self):
        base = {"cid": 1, "premise": "claim", "hypothesis": "evidence"}
        self.assertEqual(
            canonical_fever_row({**base, "fever_gold_label": "REFUTES"})["label"],
            "contradiction")
        self.assertEqual(
            canonical_fever_row({**base, "fever_gold_label": "NOT ENOUGH INFO"})["label"],
            "neutral")

    def test_integer_label_fallback(self):
        base = {"cid": 2, "premise": "claim", "hypothesis": "evidence"}
        self.assertEqual(
            canonical_fever_row({**base, "fever_gold_label": None, "label": 1})["label"],
            "neutral")


if __name__ == "__main__":
    unittest.main()
