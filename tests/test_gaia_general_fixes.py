"""Regression tests for general routing/extraction fixes found by GAIA."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "organ/consumer"),
             os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

from core_py.context_answer import answer_from_context  # noqa: E402
import core_py.shared  # noqa: E402,F401
from core_py.handle_core import _external_question  # noqa: E402
from core_py.shared import WEB_RE  # noqa: E402
from organ.claim_verify import _arith_answer, is_claim_question  # noqa: E402
from tool_system.web_fetch import _is_eval_scaffold  # noqa: E402


class WebCommandTest(unittest.TestCase):
    def test_colon_after_for_is_query_separator(self):
        m = WEB_RE.search("search the web for: A paper about regulation")
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1).strip(), "A paper about regulation")

    def test_plain_query_still_captured(self):
        m = WEB_RE.search("search the web for world cup winners")
        self.assertEqual(m.group(1).strip(), "world cup winners")


class ArithmeticClaimTest(unittest.TestCase):
    def test_date_is_not_arithmetic(self):
        self.assertFalse(is_claim_question(
            "Use density measures compiled 08/21/2023. What is the value?"))
        self.assertIsNone(_arith_answer("compiled 08/21/2023"))

    def test_date_range_is_not_arithmetic(self):
        self.assertFalse(is_claim_question(
            "What model did studies during 2018-2019 have in common?"))
        self.assertIsNone(_arith_answer("during 2018-2019"))

    def test_real_arithmetic_still_verified(self):
        self.assertTrue(is_claim_question("Is 2+2=4?"))
        verdict, detail = _arith_answer("Is 2+2=5?")
        self.assertEqual(verdict, "No")
        self.assertIn("2 + 2 = 4", detail)


class ContextAnswerTest(unittest.TestCase):
    def test_answers_from_supplied_context(self):
        text = (
            "Based on this information:\n"
            "The first US state to ratify the Constitution was Delaware [1].\n\n"
            "**Sources**\n1. [History](https://example.org)\n\n"
            "Question: Which state was first to ratify the US Constitution?\n"
            "Give the short final answer.")
        result = answer_from_context(text)
        self.assertEqual(result["value"], "Delaware")
        self.assertEqual(result["tool"], "context")

    def test_no_context_returns_none(self):
        self.assertIsNone(answer_from_context("What is the capital of France?"))

    def test_query_echo_context_is_not_evidence(self):
        text = (
            "Based on this information:\n"
            "Question What is the capital of France?\n\n"
            "Question: What is the capital of France?\n"
            "Give the short final answer.")
        self.assertIsNone(answer_from_context(text))

    def test_question_year_is_not_restated_as_count(self):
        text = (
            "Based on this information:\n"
            "A list of papers published in 2020.\n\n"
            "Question: How many papers were published in 2020?\n"
            "Give the short final answer.")
        self.assertIsNone(answer_from_context(text))


class SearchScaffoldFilterTest(unittest.TestCase):
    def test_serialized_qa_record_is_rejected(self):
        self.assertTrue(_is_eval_scaffold(
            "dataset row", '{"question":"q","answer":"a","task_id":"x"}',
            "https://example.org/data"))

    def test_normal_result_is_kept(self):
        self.assertFalse(_is_eval_scaffold(
            "Constitution of the United States",
            "The Constitution was ratified in 1788.", "https://example.org"))

    def test_search_result_page_is_rejected(self):
        self.assertTrue(_is_eval_scaffold(
            "Search: museum number 2012", "records", 
            "https://example.org/search?q=museum"))
        self.assertTrue(_is_eval_scaffold(
            "Your search results for \"foo\"", "snippet", "https://example.org"))


class ExternalQuestionTest(unittest.TestCase):
    def test_external_factual_question_offers_web_after_local_tool_refusal(self):
        self.assertTrue(_external_question(
            "In April of 1977, who was the Prime Minister of the first place "
            "mentioned by name in the Book of Esther?"))

    def test_personal_record_question_does_not_offer_web(self):
        self.assertFalse(_external_question(
            "What is my favorite color in my notes?"))


if __name__ == "__main__":
    unittest.main()
