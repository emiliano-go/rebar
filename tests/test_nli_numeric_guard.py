"""Context-aware numeric/date contradiction guard in the NLI override layer."""
from __future__ import annotations

import unittest

from organ.non_generative_pipeline import verify_nli_deterministic_override


def _reason(evidence: str, claim: str, context_aware: bool = True):
    _ent, _con, _ins, reason = verify_nli_deterministic_override(
        evidence, claim, 0.1, 0.2, 0.7, context_aware=context_aware)
    return reason


class TestContextAwareNumericGuard(unittest.TestCase):
    def test_different_subject_year_is_not_contradiction(self):
        evidence = "The Eiffel Tower was completed in 1889."
        claim = "The Statue of Liberty was completed in 1886."
        self.assertIsNone(_reason(evidence, claim))
        # The old global check treated any unseen year as a contradiction.
        self.assertEqual(
            _reason(evidence, claim, context_aware=False), "numeric_contradiction")

    def test_same_subject_year_mismatch_still_contradicts(self):
        self.assertEqual(
            _reason("The Eiffel Tower was completed in 1889.",
                   "The Eiffel Tower was completed in 1886."),
            "numeric_contradiction")

    def test_year_number_pairing_is_checked_within_one_sentence(self):
        evidence = ("In 2025 the rate limit was 250 requests per minute. "
                    "In 2026 the rate limit was 500 requests per minute.")
        self.assertIsNone(
            _reason(evidence, "The rate limit was 500 requests per minute in 2026."))
        self.assertEqual(
            _reason(evidence, "The rate limit was 250 requests per minute in 2026."),
            "year_contradiction")

    def test_money_pairing_is_checked_within_one_sentence(self):
        evidence = "In 2025, revenue was $10M. In 2026, revenue was $12M."
        self.assertIsNone(_reason(evidence, "Revenue was $12M in 2026."))
        self.assertEqual(
            _reason(evidence, "Revenue was $10M in 2026."), "year_contradiction")

    def test_dates_follow_the_named_subject(self):
        evidence = ("Alice was born on March 14, 1990. "
                    "Bob was born on March 15, 1991.")
        self.assertIsNone(_reason(evidence, "Bob was born on March 15, 1991."))
        self.assertEqual(
            _reason(evidence, "Alice was born on March 15, 1991."),
            "year_contradiction")

    def test_unrelated_subject_year_is_not_contradiction(self):
        self.assertIsNone(
            _reason("The invoice was paid in 2024.", "The contract was signed in 2025."))

    def test_same_subject_year_is_still_contradiction(self):
        self.assertEqual(
            _reason("The invoice was paid in 2024.", "The invoice was paid in 2025."),
            "year_contradiction")

    def test_negated_claim_skips_numeric_guard(self):
        # The numeric guard is skipped; the negation layer still owns the call.
        self.assertEqual(
            _reason("The invoice was paid in 2024.",
                   "The invoice was not paid in 2025."),
            "negation_contradiction")
        self.assertIsNone(
            _reason("The invoice was paid in 2024.",
                   "The parcel was not delivered in 2025."))

    def test_directional_comparatives(self):
        evidence = "Monkey Business was released in 1952."
        self.assertIsNone(_reason(evidence, "Monkey Business was made after 1950"))
        self.assertEqual(
            _reason(evidence, "Monkey Business was made before 1950"),
            "year_contradiction")
        self.assertIsNone(_reason(evidence, "Monkey Business was made before 1960"))

    def test_approximate_values_are_not_contradictions(self):
        self.assertIsNone(
            _reason("The film was released in 1952.", "The film was released around 1950"))

    def test_matching_values_do_not_contradict(self):
        self.assertIsNone(
            _reason("The meeting is on March 14, 2025 at 10:00.",
                   "The meeting is on March 14, 2025."))


if __name__ == "__main__":
    unittest.main()
