"""Tests for the NL template compiler, composition and the task corpus."""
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

    def test_task_ids_are_unique_and_the_corpus_grew(self):
        ids = [t["id"] for t in tasks.TASKS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(tasks.TASKS), 100)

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


class TestComposition(unittest.TestCase):
    def test_two_commands(self):
        self.assertEqual(dsl.compile_nl("read notes.txt and read todo.md"),
                         "read notes.txt\nread todo.md")

    def test_then_and_then(self):
        self.assertEqual(
            dsl.compile_nl("first change a to b in x.txt and then "
                           "append c to x.txt"),
            "edit x.txt replace a with b\nappend c to x.txt")

    def test_content_with_and_is_not_split_when_clauses_do_not_compile(self):
        self.assertEqual(dsl.compile_nl("append salt and pepper to notes.txt"),
                         "append 'salt and pepper' to notes.txt")
        self.assertEqual(
            dsl.compile_nl("create greeting.txt containing hello and goodbye"),
            "write greeting.txt with 'hello and goodbye'")

    def test_first_n_lines_is_not_stripped(self):
        self.assertEqual(dsl.compile_nl("first 2 lines of notes.txt"),
                         "head 2 notes.txt")

    def test_one_bad_clause_falls_back_to_single_step(self):
        self.assertEqual(dsl.compile_nl("read a.txt and nonsense"),
                         "read 'a.txt and nonsense'")

    def test_compile_plan_envelope(self):
        plan = dsl.compile_plan("read notes.txt and count notes.txt")
        self.assertEqual(plan["version"], 1)
        self.assertEqual([s["dsl"] for s in plan["steps"]],
                         ["read notes.txt", "count notes.txt"])
        self.assertIsNone(dsl.compile_plan("make me a sandwich"))


class TestReferenceCorpus(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="bash-engine-corpus-")

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def _ws(self, name="ws"):
        ws = os.path.join(self.base, name)
        shutil.rmtree(ws, ignore_errors=True)
        tasks.make_workspace(ws)
        return ws

    def test_every_reference_runs_and_reaches_the_expected_state(self):
        for task in tasks.TASKS:
            with self.subTest(task=task["id"]):
                ws = self._ws()
                eng = Engine(Policy(ws, journal_dir=os.path.join(self.base,
                                                                "j")))
                try:
                    res = eng.run(task["reference"],
                                  confirm=task.get("confirm", False))
                finally:
                    eng.close()
                self.assertTrue(res["ok"], (task["id"], res))
                if task["check"][0] == "tree":
                    exp = self._ws("exp")
                    tasks.apply_expect(exp, task["expect"])
                    self.assertEqual(tree_hash(ws), tree_hash(exp), task["id"])
                else:
                    self.assertIs(tasks.check_effects(task["check"],
                                                      res["effects"]), True,
                                  task["id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
