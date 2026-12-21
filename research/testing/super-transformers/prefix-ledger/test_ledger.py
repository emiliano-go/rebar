#!/usr/bin/env python3
"""Deterministic unit tests for the typed ledger (no BFCL data, no model).

    python test_ledger.py -v
"""
import types
import unittest

from prefix_ledger import TypedLedger, infer_type
from ledger_agent import LedgerAgent  # noqa: F401  (imports the base agent)


class FakeCall:
    def __init__(self, name, **args):
        self.name = name
        self.args = args


def unresolved(method_name, required, args=None, reason=None):
    method = types.SimpleNamespace(name=method_name, required=list(required))
    reason = reason or ("missing:" + ",".join(required))
    return types.SimpleNamespace(text="pending clause", reason=reason,
                                 method=method, args=args or {})


class TypeInferenceTest(unittest.TestCase):
    def test_file(self):
        self.assertEqual(infer_type("filename", "a.txt"), "file")
        self.assertEqual(infer_type("path", "docs/a.md"), "file")

    def test_dir(self):
        self.assertEqual(infer_type("folder", "archive"), "dir")
        self.assertEqual(infer_type("dir_name", "temp"), "dir")

    def test_id_and_number(self):
        self.assertEqual(infer_type("user_id", "USR123"), "id")
        self.assertEqual(infer_type("count", 7), "number")
        self.assertEqual(infer_type("price", 1.5), "number")

    def test_content_is_text_not_file(self):
        self.assertEqual(infer_type("content", "notes.txt"), "text")

    def test_list(self):
        self.assertEqual(infer_type("files", ["a.txt"]), "list")


class SlotTest(unittest.TestCase):
    def setUp(self):
        self.l = TypedLedger()
        self.l.ingest_call(1, FakeCall("create_file", filename="notes.txt",
                                       content="hello"), "created notes.txt")
        self.l.ingest_call(2, FakeCall("get_user", user_id="USR7"),
                           '{"user_id": "USR7", "count": 3}')

    def test_exact_result_key(self):
        self.assertEqual(self.l.slot("user_id"), "USR7")
        self.assertEqual(self.l.slot("count"), 3)

    def test_filename_alias(self):
        self.assertEqual(self.l.slot("file_name"), "notes.txt")

    def test_content_alias(self):
        self.assertEqual(self.l.slot("message"), "hello")

    def test_unknown_param(self):
        self.assertIsNone(self.l.slot("passport_number"))


class ResolveTextTest(unittest.TestCase):
    def setUp(self):
        self.l = TypedLedger()
        self.l.ingest_call(1, FakeCall("cd", folder="document"),
                           "moved to document")
        self.l.ingest_call(1, FakeCall("create_file", filename="a.txt",
                                       content="one"), "created a.txt")

    def test_object_pronoun(self):
        self.assertEqual(self.l.resolve_text("sort it by line"),
                         "sort 'a.txt' by line")

    def test_dummy_it_untouched(self):
        text = "it's a smart move to secure the plan"
        self.assertEqual(self.l.resolve_text(text), text)

    def test_turn_with_file_literal_untouched(self):
        text = "juxtapose it with 'previous.pdf'"
        self.assertEqual(self.l.resolve_text(text), text)

    def test_previous_file(self):
        self.assertEqual(self.l.resolve_text("copy the previous file to temp"),
                         "copy 'a.txt' to temp")

    def test_possessive_contents(self):
        self.assertEqual(self.l.resolve_text("view its contents"),
                         "view the contents of 'a.txt'")

    def test_ordinal_from_list(self):
        self.l.ingest_call(2, FakeCall("ls", a=True), "['x.txt', 'y.txt']")
        self.assertEqual(self.l.resolve_text("open the second file"),
                         "open 'y.txt'")

    def test_ordinal_last(self):
        self.l.ingest_call(2, FakeCall("ls", a=True), "['x.txt', 'y.txt']")
        self.assertEqual(self.l.resolve_text("open the last file"),
                         "open 'y.txt'")

    def test_no_antecedent_is_identity(self):
        empty = TypedLedger()
        text = "sort it and copy the previous file"
        self.assertEqual(empty.resolve_text(text), text)


class PendingFillTest(unittest.TestCase):
    def setUp(self):
        self.l = TypedLedger()

    def test_number_follow_up(self):
        u = unresolved("tail", ["num_lines"])
        self.assertEqual(self.l.pending_fill(
            u, "To be exact, it should be last 20 lines."), {"num_lines": 20})

    def test_named_file_follow_up(self):
        u = unresolved("create_file", ["filename"])
        self.assertEqual(self.l.pending_fill(
            u, "The document name should be 'TeamNotes.txt'."),
            {"filename": "TeamNotes.txt"})

    def test_bare_file_follow_up(self):
        u = unresolved("cat", ["filename"])
        self.assertEqual(self.l.pending_fill(
            u, "The specific file is final_report.pdf."),
            {"filename": "final_report.pdf"})

    def test_no_value(self):
        u = unresolved("tail", ["num_lines"])
        self.assertEqual(self.l.pending_fill(u, "Please continue."), {})


class SummaryTest(unittest.TestCase):
    def test_summary_counts(self):
        l = TypedLedger()
        l.ingest_user(1, "use 'a.txt'")
        l.ingest_call(1, FakeCall("cat", filename="a.txt"), "content")
        s = l.summary()
        self.assertEqual(s["by_origin"]["user"], 2)  # quoted + bare file
        self.assertEqual(s["by_origin"]["arg"], 1)
        self.assertGreaterEqual(s["entries"], 3)


if __name__ == "__main__":
    unittest.main()
