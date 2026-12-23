"""Unit tests for the multi-turn planning organ and its agent guard."""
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
    MTPlanner,
    compact_result,
    compose_query,
    mt_planner_on,
    specs_from_catalogue,
)
from training.mt_planner_data import (  # noqa: E402
    context_nocall_rows,
    normalise_query,
    shortlist_rows,
    synthesise_multicall,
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

    def test_planner_without_checkpoint_abstains(self):
        missing = os.path.join(tempfile.gettempdir(),
                               "mt_planner_does_not_exist.pt")
        planner = MTPlanner(ckpt=missing)
        self.assertFalse(planner.available())
        self.assertEqual(planner.calls("print the file",
                                       specs_from_catalogue(CATALOGUE)), [])

    def test_flag_is_opt_in(self):
        saved = os.environ.pop("REBAR_MT_PLANNER", None)
        try:
            self.assertFalse(mt_planner_on())
            os.environ["REBAR_MT_PLANNER"] = "1"
            self.assertTrue(mt_planner_on())
        finally:
            os.environ.pop("REBAR_MT_PLANNER", None)
            if saved is not None:
                os.environ["REBAR_MT_PLANNER"] = saved


class AgentGuardTest(unittest.TestCase):
    """The learned fallback must abstain before it can touch the environment."""

    def setUp(self):
        import bfcl_mt_agent as MT
        self.MT = MT
        saved = os.environ.pop("REBAR_MT_PLANNER", None)
        self.addCleanup(self._restore, saved)

    def _restore(self, saved):
        os.environ.pop("REBAR_MT_PLANNER", None)
        if saved is not None:
            os.environ["REBAR_MT_PLANNER"] = saved

    def _fake(self, pending=()):
        return SimpleNamespace(
            pending=list(pending),
            catalogue=dict(CATALOGUE),
            _mt_planner_on=lambda: True,
        )

    def test_flag_off_abstains(self):
        fake = self._fake()
        self.assertIsNone(
            self.MT.MultiTurnAgent._mt_turn_plan(fake, "print the file"))

    def test_pending_argument_retry_abstains(self):
        os.environ["REBAR_MT_PLANNER"] = "1"
        unresolved = self.MT.Unresolved("delete it", "no_file",
                                        method=CATALOGUE["cat"])
        fake = self._fake(pending=[unresolved])
        self.assertIsNone(
            self.MT.MultiTurnAgent._mt_turn_plan(fake, "delete it"))

    def test_missing_checkpoint_abstains(self):
        os.environ["REBAR_MT_PLANNER"] = "1"
        os.environ["REBAR_MT_PLANNER_CKPT"] = os.path.join(
            tempfile.gettempdir(), "mt_planner_does_not_exist.pt")
        try:
            fake = self._fake()
            self.assertIsNone(
                self.MT.MultiTurnAgent._mt_turn_plan(fake, "print the file"))
        finally:
            os.environ.pop("REBAR_MT_PLANNER_CKPT", None)


class PlannerDataTest(unittest.TestCase):
    """The multi-turn row builders keep context and targets consistent."""

    @staticmethod
    def row(turn, tool, calls):
        functions = [
            {"name": "cat", "description": "show a file",
             "parameters": {"type": "dict",
                            "properties": {"file_name": {"type": "string"}},
                            "required": ["file_name"]}},
            {"name": "cd", "description": "change directory",
             "parameters": {"type": "dict",
                            "properties": {"folder": {"type": "string"}},
                            "required": ["folder"]}},
        ]
        return {"query": "Previous result: {\"file\": \"app.log\"}\nUser: " + turn,
                "functions": functions,
                "calls": [{"name": tool, "args": args} for tool, args in calls]}

    def test_normalise_query_is_canonical(self):
        row = self.row("show it", "cat", [("cat", {"file_name": "app.log"})])
        self.assertEqual(normalise_query(row["query"]),
                         'Previous tool result: {"file": "app.log"}\n'
                         "User: show it")

    def test_multicall_pairs_same_catalogue(self):
        rows = [
            self.row("show a", "cat", [("cat", {"file_name": "a"})]),
            self.row("show b", "cat", [("cat", {"file_name": "b"})]),
            self.row("go", "cd", [("cd", {"folder": "x"})]),
        ]
        out = synthesise_multicall(rows, seed=0, max_calls=3)
        # the three rows share one catalogue, so one pair is produced and the
        # odd row is left alone
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]["calls"]), 2)
        self.assertIn("Previous tool result:", out[0]["query"])
        self.assertIn("User:", out[0]["query"])

    def test_multicall_respects_call_budget(self):
        rows = [
            self.row("show a", "cat", [("cat", {"file_name": "a"}),
                                       ("cd", {"folder": "x"})]),
            self.row("show b", "cat", [("cat", {"file_name": "b"}),
                                       ("cd", {"folder": "y"})]),
        ]
        self.assertEqual(synthesise_multicall(rows, seed=0, max_calls=3), [])

    def test_nocall_rows_keep_context_only_when_catalogues_meet(self):
        rows = [self.row("show a", "cat", [("cat", {"file_name": "a"})])]
        nocall = [
            {"query": "hello there", "functions": rows[0]["functions"],
             "calls": []},
            {"query": "what is the weather", "calls": [],
             "functions": [{"name": "weather", "description": "",
                            "parameters": {"type": "dict",
                                           "properties": {}}}]},
        ]
        out = context_nocall_rows(rows, nocall, seed=0)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0]["query"].startswith("Previous tool result:"))
        self.assertEqual(out[0]["calls"], [])
        self.assertEqual(out[1]["query"], "User: what is the weather")

    def test_shortlist_rows_drops_unreachable_calls(self):
        row = self.row("show it", "cat", [("cat", {"file_name": "a"})])
        # the call names a method the catalogue does not offer: no shortlist
        # can serve it, so the row is dropped
        unreachable = {**row,
                       "calls": [{"name": "missing", "args": {}}]}
        self.assertEqual(shortlist_rows([unreachable], selector=None, k=8),
                         [])
        kept = shortlist_rows([row], selector=None, k=8)
        self.assertEqual(len(kept), 1)
        self.assertEqual([c["name"] for c in kept[0]["calls"]], ["cat"])


if __name__ == "__main__":
    unittest.main()
