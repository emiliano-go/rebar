"""Unit tests for the multi-turn planning organ."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tool_system"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from organ.mt_plan import (  # noqa: E402
    MTMethodSelector,
    compact_result,
    compose_query,
    specs_from_catalogue,
)


def method(name, description="", properties=None, required=()):
    return SimpleNamespace(name=name, description=description,
                           properties=properties or {},
                           required=list(required))


CATALOGUE = {
    "cat": method("cat", "Display the contents of a file.",
                  {"file_name": {"type": "string"}}, ["file_name"]),
    "cd": method("cd", "Change the current working directory.",
                 {"folder": {"type": "string"}}, ["folder"]),
    "grep": method("grep", "Search a file for a pattern.",
                   {"file_name": {"type": "string"},
                    "pattern": {"type": "string"}},
                   ["file_name", "pattern"]),
}


class ComposeQueryTest(unittest.TestCase):
    def test_context_shape(self):
        query = compose_query(
            "print it", previous=['{"file": "build.log"}', "other"],
            pending=["move the file"], state_lines=["cwd=/tmp"])
        self.assertEqual(
            query,
            'Previous tool result: {"file": "build.log"}\n'
            'Previous tool result: other\n'
            "Pending request: move the file\n"
            "State: cwd=/tmp\n"
            "User: print it")

    def test_no_context_is_just_the_turn(self):
        self.assertEqual(compose_query("hello"), "User: hello")

    def test_result_is_compact_and_bounded(self):
        value = {"a": "x" * 100, "b": [1, 2]}
        text = compact_result(value, limit=40)
        self.assertLessEqual(len(text), 40)
        self.assertTrue(text.endswith("~"))
        self.assertNotIn("\n", text)

    def test_specs_from_catalogue(self):
        specs = specs_from_catalogue(CATALOGUE)
        self.assertEqual(set(specs), set(CATALOGUE))
        self.assertEqual(specs["grep"]["parameters"]["required"],
                         ["file_name", "pattern"])
        self.assertEqual(specs["cd"]["parameters"]["properties"],
                         {"folder": {"type": "string"}})

    def test_selector_ranks_the_catalogue(self):
        selector = MTMethodSelector()
        ranked = selector.rank("change the directory to /tmp",
                               specs_from_catalogue(CATALOGUE))
        self.assertEqual(len(ranked), len(CATALOGUE))
        self.assertEqual(ranked[0][0], "cd")


if __name__ == "__main__":
    unittest.main()
