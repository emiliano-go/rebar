"""Tests for correction clauses that refer to the previous action."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from bfcl_mt_agent import Call, MultiTurnAgent


class _Dummy:
    def __init__(self):
        self.state = SimpleNamespace(pending_method="",
                                    last_result={"method": "add_to_watchlist"})
        self.calls = []

    def method(self, name):
        if name == "add_to_watchlist":
            return SimpleNamespace(name=name)
        return None

    def _plan_continuation(self, method, clause):
        self.calls.append((method.name, clause))
        return ["Call(add_to_watchlist(stock='QUAS'))"]

    def _fallback_plan(self, clause):
        return None


class CorrectionTest(unittest.TestCase):
    def test_correction_retries_last_method(self):
        dummy = _Dummy()
        plan = MultiTurnAgent._continue_from_state(
            dummy, "Actually no, it should be Quasar Ltd's stock")
        self.assertEqual(plan, ["Call(add_to_watchlist(stock='QUAS'))"])
        self.assertEqual(dummy.calls[0][0], "add_to_watchlist")

    def test_non_correction_does_not_force_last_method(self):
        dummy = _Dummy()
        plan = MultiTurnAgent._continue_from_state(
            dummy, "Please schedule a meeting tomorrow")
        self.assertIsNone(plan)
        self.assertEqual(dummy.calls, [])

    def test_read_only_supply_retries_last_method(self):
        class SupplyDummy:
            states = [SimpleNamespace(text="What is inside the report?")]
            facts = SimpleNamespace(last={"method": "cat"})

            def method(self, name):
                return SimpleNamespace(name=name) if name == "cat" else None

            def _plan_continuation(self, method, clause):
                return ["Call(cat(file_name='report.txt'))"]

        self.assertEqual(
            MultiTurnAgent._supply_plan(
                SupplyDummy(), "The file is 'report.txt'"),
            ["Call(cat(file_name='report.txt'))"])

    def test_mutating_supply_does_not_repeat_last_method(self):
        class SupplyDummy:
            states = [SimpleNamespace(text="Create a file")]
            facts = SimpleNamespace(last={"method": "touch"})

            def method(self, name):
                return SimpleNamespace(name=name)

        self.assertIsNone(MultiTurnAgent._supply_plan(
            SupplyDummy(), "The file is 'report.txt'"))

    def test_supply_literal_replaces_placeholder_argument(self):
        class SupplyDummy:
            states = [SimpleNamespace(
                text="Locate any file with that a special word in it")]
            facts = SimpleNamespace(last={
                "method": "find", "args": {"name": "that", "path": "."}})

            def method(self, name):
                return SimpleNamespace(name=name) if name == "find" else None

            def _plan_continuation(self, method, clause):
                return [Call("find", {"name": "that", "path": "."})]

        plan = MultiTurnAgent._supply_plan(
            SupplyDummy(), "The special word is analysis")
        self.assertEqual(plan[0].args["name"], "analysis")


if __name__ == "__main__":
    unittest.main()
