"""Tests for the top-level conversation/method/scope/reference heads."""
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
from organ.clause_scope_head import classify as scope_classify, is_requested  # noqa: E402
from organ.reference_source_head import resolve as resolve_ref  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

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
        for name in ("conversation_head", "method_choice_head",
                     "clause_scope_head", "reference_source_head"):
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


@unittest.skipUnless(HAVE_TORCH and Path(ROOT / H.HEADS["clause_scope_head"]["path"]).is_file(),
                     "clause-scope checkpoint/torch not available")
class ClauseScopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev = os.environ.get("REBAR_CLAUSE_SCOPE_HEAD")
        os.environ["REBAR_CLAUSE_SCOPE_HEAD"] = "1"

    @classmethod
    def tearDownClass(cls):
        if cls._prev is None: os.environ.pop("REBAR_CLAUSE_SCOPE_HEAD", None)
        else: os.environ["REBAR_CLAUSE_SCOPE_HEAD"] = cls._prev

    def test_condition_does_not_become_extra_goal(self):
        q = ("I'm planning ahead for our big trip and realized our car's fuel "
             "tank is running low. It would be great if you could top it up "
             "with an additional 30 gallons before I turn on the ignition "
             "using the 'START' mode.")
        self.assertFalse(is_requested(q, "startEngine"))

    def test_direct_request_is_requested(self):
        self.assertTrue(is_requested("Please start the engine.", "startEngine"))

    def test_quoted_action_is_quoted(self):
        r = scope_classify("Send a message saying 'please start the engine'.",
                           "startEngine")
        self.assertEqual(r["label"], "quoted")


@unittest.skipUnless(HAVE_TORCH and Path(ROOT / H.HEADS["reference_source_head"]["path"]).is_file(),
                     "reference-source checkpoint/torch not available")
class ReferenceSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev = os.environ.get("REBAR_REFERENCE_SOURCE_HEAD")
        os.environ["REBAR_REFERENCE_SOURCE_HEAD"] = "1"

    @classmethod
    def tearDownClass(cls):
        if cls._prev is None: os.environ.pop("REBAR_REFERENCE_SOURCE_HEAD", None)
        else: os.environ["REBAR_REFERENCE_SOURCE_HEAD"] = cls._prev

    def test_second_file(self):
        q = "Could you display the entire content of the second file found."
        r = resolve_ref(q, "file_name",
                        [{"value": "config.py", "source": "state"},
                         {"value": "real_config.py", "source": "state"}])
        self.assertEqual(r["source"], "state")
        self.assertEqual(r["index"], 1)
        self.assertEqual(r["value"], "real_config.py")

    def test_missing_reference_abstains(self):
        r = resolve_ref("what is the weather", "file_name",
                        [{"value": "a.txt", "source": "state"},
                         {"value": "b.txt", "source": "state"}])
        self.assertEqual(r["source"], "missing")

    def test_explicit_span(self):
        r = resolve_ref("use beta", "value",
                        [{"value": "alpha", "source": "prior_result"},
                         {"value": "beta", "source": "current_span"}])
        self.assertEqual(r["source"], "current_span")
        self.assertEqual(r["value"], "beta")


if __name__ == "__main__":
    unittest.main()
