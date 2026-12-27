"""Scaffold continuation rules and the benchmark-record row filter."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "bench", "gaia_full"),
             os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

import common  # noqa: E402
import web_fetch  # noqa: E402


class UploadContinuationTest(unittest.TestCase):
    def test_receive_is_read_then_question_asked(self):
        state = {}
        receipt = {"status": "done", "tool": "docs", "action": "receive"}
        self.assertEqual(common.next_gaia_prompt(receipt, "Q?", state),
                         "read that file")
        ingested = {"status": "done", "tool": "docs", "action": "ingest"}
        self.assertEqual(common.next_gaia_prompt(ingested, "Q?", state), "Q?")
        self.assertIsNone(common.next_gaia_prompt(ingested, "Q?", state))


class BenchmarkRecordFilterTest(unittest.TestCase):
    def test_serialised_answer_record_is_dropped(self):
        self.assertTrue(web_fetch._is_benchmark_record(
            "dataset", '"task_id" : "x" , "Level" : 1 , "Final answer" : "17"'))

    def test_prose_is_kept(self):
        self.assertFalse(web_fetch._is_benchmark_record(
            "Moon", "The perigee of the Moon is about 356,500 km."))

    def test_quiz_prose_is_kept(self):
        self.assertFalse(web_fetch._is_benchmark_record(
            "quiz", "Question: what is x? Final answer: 4"))


if __name__ == "__main__":
    unittest.main()


class RestatedQueryRowTest(unittest.TestCase):
    QUERY = ("which contributor to the release notes has the same name as "
             "a former head of government listed in the table below today")

    def test_row_restating_long_query_run_is_dropped(self):
        row = {"title": "list", "snippet": "Q: which contributor to the "
               "release notes has the same name as a former head of "
               "government listed", "url": "https://example.org"}
        self.assertTrue(web_fetch._restates_query(row, self.QUERY))

    def test_topical_row_is_kept(self):
        row = {"title": "Release notes", "snippet": "The contributor list "
               "for version 4 includes many names.", "url": "x"}
        self.assertFalse(web_fetch._restates_query(row, self.QUERY))
