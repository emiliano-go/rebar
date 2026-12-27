"""Invariant tests for transactional turn planning and pending commitments."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

import bfcl_mt_agent as MT  # noqa: E402


class TransactionContractTest(unittest.TestCase):
    def test_one_sentence_is_one_atomic_request_unit(self):
        units = MT.split_request_units(
            "Open the folder and create the report. Then close the window.")
        self.assertEqual(len(units), 2)
        self.assertIn("create", units[0])

    def test_missing_function_commitment_is_carryable(self):
        item = MT.Unresolved("make a new directory called archive",
                             "missing_function:mkdir")
        self.assertTrue(item.carryable())

    def test_missing_slot_commitment_is_carryable(self):
        item = MT.Unresolved("draft a document", "missing:file_name")
        self.assertTrue(item.carryable())

    def test_phrase_is_not_a_path_argument(self):
        method = MT.Method({
            "name": "touch",
            "description": "Create a file in the current directory.",
            "parameters": {
                "type": "dict",
                "properties": {"file_name": {"type": "string",
                                             "description": "file name"}},
                "required": ["file_name"],
            },
        })
        agent = object.__new__(MT.MultiTurnAgent)
        bad = MT.Call("touch", {"file_name": "keeping track"})
        good = MT.Call("touch", {"file_name": "TeamNotes.txt"})
        self.assertEqual(
            agent._call_argument_issue(method, bad, "draft a document"),
            "missing:file_name")
        self.assertIsNone(
            agent._call_argument_issue(
                method, good, "draft a document named 'TeamNotes.txt'"))

    def test_supplied_value_reads_should_be_form(self):
        values = MT._supplied_values(
            "The document name should be 'TeamNotes.txt'.", ["file_name"])
        self.assertIn("'TeamNotes.txt'", values)


if __name__ == "__main__":
    unittest.main()
