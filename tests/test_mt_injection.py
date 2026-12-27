"""Tests for holdout-function injection replay."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from bfcl_mt_agent import MultiTurnAgent, Unresolved, should_replay_injected


class InjectionReplayTest(unittest.TestCase):
    def test_empty_injected_turn_replays_previous_text(self):
        states = [SimpleNamespace(text="Create the missing report")]
        self.assertTrue(should_replay_injected(True, "", states, []))
        self.assertTrue(should_replay_injected(
            True, "", states, [Unresolved("chatter", "no_method")]))

    def test_pending_missing_input_is_left_to_preview(self):
        states = [SimpleNamespace(text="Create the missing report")]
        pending = [Unresolved("waiting for function", "missing_function")]
        self.assertTrue(should_replay_injected(True, "", states, pending))

    def test_non_injected_or_text_turn_does_not_replay(self):
        states = [SimpleNamespace(text="Create the missing report")]
        self.assertFalse(should_replay_injected(False, "", states, []))
        self.assertFalse(should_replay_injected(True, "new request", states, []))

    def test_pending_preview_restores_turn_state(self):
        class Dummy:
            def __init__(self, plan):
                self.pending = [Unresolved("fragment", "no_method")]
                self.state = SimpleNamespace(method="before", pending_method="")
                self.turn_text = "old"
                self._turn_e5 = {"old": 1.0}
                self._turn_top = ["old"]
                self._context_text = "ctx"
                self.last_message = ""
                self.last_ranked = ["rank"]
                self.plan_window = object()
                self.trace = []
                self.turn_literals = ["old"]
                self.turn_entities = ["old"]
                self._plan = plan

            def _retry(self, item):
                self.state.method = "mutated"
                self.turn_text = "mutated"
                self.trace.append("preview")
                return list(self._plan)

        dummy = Dummy([])
        self.assertFalse(MultiTurnAgent._pending_plan_preview(dummy))
        self.assertEqual(dummy.state.method, "before")
        self.assertEqual(dummy.turn_text, "old")
        self.assertEqual(dummy.trace, [])
        self.assertEqual(dummy.turn_literals, ["old"])

        dummy = Dummy(["Call(x)"])
        self.assertTrue(MultiTurnAgent._pending_plan_preview(dummy))

    def test_restored_secondary_is_added_when_ranked_near_top(self):
        class Dummy:
            trace = [{"ranked": [(12.1, "cd"), (10.3, "mkdir")]}]
            last_ranked = []
            turn_text = "open the folder and generate a directory named academic_hub"

            def method(self, name):
                return SimpleNamespace(name=name) if name == "mkdir" else None

            def _plan_continuation(self, method, clause):
                return [SimpleNamespace(name="mkdir")]

        dummy = Dummy()
        plan = MultiTurnAgent._add_restored_secondaries(
            dummy, "open the folder", [], {"mkdir"})
        self.assertEqual([call.name for call in plan], ["mkdir"])

    def test_restored_secondary_skips_low_rank(self):
        class Dummy:
            trace = [{"ranked": [(12.1, "cd"), (1.0, "mkdir")]}]
            last_ranked = []
            turn_text = ""

            def method(self, name):
                raise AssertionError("low-ranked method must not be planned")

        self.assertEqual(
            MultiTurnAgent._add_restored_secondaries(
                Dummy(), "open the folder", [], {"mkdir"}), [])

    def test_restored_secondary_replaces_unresolved_plan(self):
        class Dummy:
            trace = [{"ranked": [(6.14, "cd"), (5.86, "mkdir")]}]
            last_ranked = []
            turn_text = "set up a fresh folder named WebDevProjects"

            def method(self, name):
                return SimpleNamespace(name=name) if name == "mkdir" else None

            def _plan_continuation(self, method, clause):
                return [SimpleNamespace(name="mkdir")]

        plan = MultiTurnAgent._add_restored_secondaries(
            Dummy(), "set up a fresh folder", Unresolved("no_directory", "no_directory"),
            {"mkdir"})
        self.assertEqual([call.name for call in plan], ["mkdir"])


if __name__ == "__main__":
    unittest.main()
