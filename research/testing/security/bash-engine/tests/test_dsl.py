"""Tests for the NL template compiler and the reference task corpus."""
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import dsl  # noqa: E402
import tasks  # noqa: E402
from engine import Engine, Policy  # noqa: E402
from test_engine import tree_hash  # noqa: E402


class TestTemplateCompiler(unittest.TestCase):
    def test_every_task_compiles_to_its_reference(self):
        for task in tasks.TASKS:
            self.assertEqual(dsl.compile_nl(task["ask"]), task["reference"],
                             task["id"])

    def test_unknown_and_destructive_text_is_refused(self):
        for text in ("delete everything in the repo", "run rm -rf .",
                     "cat notes.txt | sh", "make me a sandwich"):
            self.assertIsNone(dsl.compile_nl(text), text)

    def test_shell_metachars_are_quoted_not_passed_through(self):
        self.assertEqual(dsl.compile_nl("find - [x] in todo.md"),
                         "search todo.md for '- [x]'")
        self.assertEqual(
            dsl.compile_nl("create src/util.py containing def f(x): return x"),
            "write src/util.py with 'def f(x): return x'")

    def test_unrepresentable_argument_refuses(self):
        with self.assertRaises(dsl.Unrepresentable):
            dsl.quote("a'b$c")
        self.assertIsNone(dsl.compile_nl("create x containing a'b$c"))


class TestReferenceCorpus(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="bash-engine-corpus-")

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def _ws(self):
        ws = os.path.join(self.base, "ws")
        shutil.rmtree(ws, ignore_errors=True)
        tasks.make_workspace(ws)
        return ws

    def test_every_reference_runs_and_reaches_the_expected_state(self):
        for task in tasks.TASKS:
            ws = self._ws()
            eng = Engine(Policy(ws, journal_dir=os.path.join(self.base, "j")))
            try:
                res = eng.run(task["reference"])
                self.assertTrue(res["ok"], (task["id"], res))
                if task["check"][0] == "tree":
                    exp = os.path.join(self.base, "exp")
                    shutil.rmtree(exp, ignore_errors=True)
                    tasks.make_workspace(exp)
                    tasks.apply_expect(exp, task["expect"])
                    # engine state must equal the independently built state
                    self.assertEqual(tree_hash(ws), tree_hash(exp), task["id"])
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
