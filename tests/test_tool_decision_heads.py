"""Tests for the top-level method-choice head."""
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tool_system"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from organ import head_registry as H  # noqa: E402
from organ.method_choice_head import (MethodChoiceHead, reset_method_choice_head)  # noqa: E402


DOCS = "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/multi_turn_func_doc/gorilla_file_system.json"


def _file_specs():
    specs = {}
    with open(DOCS) as fh:
        for line in fh:
            if line.strip():
                fn = json.loads(line)
                specs[str(fn["name"])] = fn
    return specs


class RegistryTest(unittest.TestCase):
    def test_tool_heads_are_registered(self):
        for name in ("method_choice_head",):
            self.assertIn(name, H.HEADS)
            self.assertTrue((ROOT / H.HEADS[name]["organ"]).is_file())


@unittest.skipUnless(Path(ROOT / H.HEADS["method_choice_head"]["path"]).is_file(),
                     "method-choice checkpoint not shipped")
class MethodChoiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev = os.environ.get("REBAR_METHOD_CHOICE_HEAD")
        os.environ["REBAR_METHOD_CHOICE_HEAD"] = "1"

    @classmethod
    def tearDownClass(cls):
        if cls._prev is None: os.environ.pop("REBAR_METHOD_CHOICE_HEAD", None)
        else: os.environ["REBAR_METHOD_CHOICE_HEAD"] = cls._prev

    def test_tail_beats_cat_for_last_line(self):
        h = MethodChoiceHead.from_weights()
        specs = _file_specs()
        q = ("Find a file named 'config.py' somewhere deep in the file system "
             "and once you have located it, display the last line of the first "
             "occuring file.")
        names = [n for n, _ in h.rank(q, specs)]
        self.assertEqual(names[0], "tail")

    def test_cat_beats_tail_for_entire_content(self):
        h = MethodChoiceHead.from_weights()
        specs = _file_specs()
        q = "Could you display the entire content of the second file found."
        names = [n for n, _ in h.rank(q, specs)]
        self.assertEqual(names[0], "cat")


if __name__ == "__main__":
    unittest.main()
