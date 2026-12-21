"""Tests for the structured JSON plan path (validate, preview, run, undo)."""
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import plan  # noqa: E402
import tasks  # noqa: E402
from engine import Engine, Policy  # noqa: E402
from test_engine import tree_hash  # noqa: E402


class PlanFixture(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="bash-engine-plan-")
        self.ws = os.path.join(self.base, "ws")
        tasks.make_workspace(self.ws)
        self.engine = Engine(Policy(self.ws,
                                    journal_dir=os.path.join(self.base, "j")))

    def tearDown(self):
        self.engine.close()
        shutil.rmtree(self.base, ignore_errors=True)

    def fresh_hash(self):
        return tree_hash(self.ws)

    def expected_hash(self, expect):
        exp = os.path.join(self.base, "exp")
        shutil.rmtree(exp, ignore_errors=True)
        tasks.make_workspace(exp)
        tasks.apply_expect(exp, expect)
        return tree_hash(exp)


class TestPlanTasks(PlanFixture):
    def test_plan_task_count(self):
        self.assertGreaterEqual(len(tasks.PLAN_TASKS), 20)

    def _reset(self):
        self.engine.close()
        shutil.rmtree(self.ws, ignore_errors=True)
        shutil.rmtree(os.path.join(self.base, "j"), ignore_errors=True)
        tasks.make_workspace(self.ws)
        self.engine = Engine(Policy(
            self.ws, journal_dir=os.path.join(self.base, "j")))

    def test_every_plan_task(self):
        for task in tasks.PLAN_TASKS:
            self._reset()
            with self.subTest(task=task["id"]):
                self._run_task(task)

    def _run_task(self, task):
        ok, rec = plan.score_task(self.engine, task, tree_hash,
                                  self.expected_hash, tasks.check_effects)
        self.assertTrue(ok, rec)


class TestPlanApi(PlanFixture):
    def test_normalize_envelope_and_list(self):
        self.assertEqual(
            [s["dsl"] for s in plan.normalize_plan(
                {"version": 1, "steps": ["read a.txt", "stat b"]})],
            ["read a.txt", "stat b"])
        self.assertEqual(
            [s["dsl"] for s in plan.normalize_plan(["read a.txt"])],
            ["read a.txt"])

    def test_structured_step_rendering(self):
        steps = plan.normalize_plan([
            {"verb": "read", "args": {"path": "a b.txt", "start": 1,
                                      "end": 2}},
            {"verb": "insert", "args": {"path": "x", "line": 2,
                                       "content": "hi", "side": "before"}},
            {"verb": "copy", "args": {"src": "a", "dst": "b"}},
        ])
        self.assertEqual([s["dsl"] for s in steps],
                         ["read 'a b.txt' lines 1-2",
                          "insert x before 2 with hi", "copy a to b"])

    def test_structured_step_errors(self):
        bad = [
            {"verb": "head", "args": {"path": "x"}},
            {"verb": "read", "args": {"path": "x", "bogus": 1}},
            {"verb": "nope", "args": {}},
            {"verb": "insert", "args": {"path": "x", "line": 1,
                                       "content": "y", "side": "middle"}},
            {"dsl": "read x", "verb": "read", "args": {"path": "x"}},
        ]
        for step in bad:
            with self.assertRaises(plan.PlanError, msg=step):
                plan.normalize_plan([step])

    def test_envelope_errors(self):
        for bad, reason in [
            ({"version": 2, "steps": ["read a"]}, "plan_version"),
            ({"steps": []}, "plan_schema"),
            ({"steps": ["read a"], "bogus": 1}, "plan_schema"),
            (["undo"], "plan_schema"),
            (["read a\nremove b"], "plan_injection"),
            (["read a"] * 33, "plan_too_long"),
        ]:
            with self.assertRaises(plan.PlanError, msg=bad) as ctx:
                plan.normalize_plan(bad)
            self.assertEqual(ctx.exception.reason, reason)

    def test_extract_json(self):
        self.assertEqual(plan.extract_json('```json\n{"steps": ["read a"]}\n```'),
                         {"steps": ["read a"]})
        self.assertEqual(plan.extract_json('ok: {"steps": ["read a"]} done'),
                         {"steps": ["read a"]})
        with self.assertRaises(plan.PlanError):
            plan.extract_json("no json here")

    def test_preview_is_shadow_only_and_sees_dependent_steps(self):
        fresh = self.fresh_hash()
        res = plan.preview(self.engine, ["write a.txt with one",
                                         "append two to a.txt"])
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.fresh_hash(), fresh)
        self.assertEqual([c["path"] for c in res["changes"]], ["a.txt"])
        self.assertFalse(os.path.exists(os.path.join(self.ws, "a.txt")))

    def test_preview_reports_overwrite_as_modified(self):
        res = plan.preview(self.engine, ["write notes.txt with replaced"])
        kinds = {c["path"]: c["change"] for c in res["changes"]}
        self.assertEqual(kinds.get("notes.txt"), "modified")

    def test_read_only_preview(self):
        res = plan.preview(self.engine, ["read notes.txt", "count notes.txt"])
        self.assertTrue(res["ok"], res)
        self.assertEqual(len(res["effects"]), 2)
        self.assertEqual(res["changes"], [])

    def test_plan_too_large(self):
        engine = Engine(Policy(self.ws, max_plan_bytes=8,
                               journal_dir=os.path.join(self.base, "j2")))
        try:
            with self.assertRaises(plan.PlanError) as ctx:
                plan.preview(engine, ["write a.txt with x"])
            self.assertEqual(ctx.exception.reason, "plan_too_large")
        finally:
            engine.close()

    def test_execute_and_undo(self):
        res = plan.execute(self.engine, ["edit notes.txt replace beta with B"])
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["journaled"], 1)
        self.assertEqual(res["undo"], "undo 1")
        self.assertTrue(plan.undo_plan(self.engine, res)["ok"])
        rows = self.engine.run("read notes.txt")["effects"][0]["rows"]
        self.assertEqual(rows, ["alpha", "beta", "gamma"])

    def test_undo_plan_with_no_changes(self):
        res = plan.execute(self.engine, ["read notes.txt"])
        self.assertTrue(res["ok"])
        with self.assertRaises(plan.PlanError) as ctx:
            plan.undo_plan(self.engine, res)
        self.assertEqual(ctx.exception.reason, "nothing_to_undo")

    def test_model_plan_path(self):
        reply = ('I would edit it: {"version": 1, "steps": '
                 '[{"verb": "replace", "args": {"path": "notes.txt", '
                 '"old": "beta", "new": "B"}}]}')
        res = plan.run_model_plan(self.engine, reply)
        self.assertTrue(res["ok"], res)
        rows = self.engine.run("read notes.txt")["effects"][0]["rows"]
        self.assertEqual(rows, ["alpha", "B", "gamma"])

    def test_journaled_path_is_reserved(self):
        res = self.engine.run("read .engine-journal/x")
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "reserved_path")


if __name__ == "__main__":
    unittest.main(verbosity=2)
