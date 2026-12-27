"""Contract tests for the schema-conditioned actionability head."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tool_system"):
    if path not in sys.path:
        sys.path.insert(0, str(path))

from organ import actionability_head as A  # noqa: E402


class ActionabilityHeadContractTest(unittest.TestCase):
    def test_disabled_head_returns_safe_call_default(self):
        with mock.patch.dict(os.environ, {"REBAR_ACTIONABILITY_HEAD": "0"},
                             clear=False):
            self.assertFalse(A.enabled())
            out = A.classify("list the folder",
                             [{"name": "ls", "description": "List files",
                               "parameters": {"properties": {},
                                              "required": []}}])
        self.assertEqual(out["action"], "call")
        self.assertEqual(out["capability"], "satisfiable")
        self.assertFalse(A.is_missing_method("list the folder", []))

    def test_offered_schema_is_part_of_input(self):
        tools = [{"name": "create_directory",
                  "description": "Create a directory in the file system.",
                  "parameters": {"properties": {"dir_name": {"type": "string"}},
                                 "required": ["dir_name"]}}]
        text, numeric = A.build_input(
            "make a new folder", tools,
            pair=[0.25])
        # The schema set is encoded in the numeric aggregate/pair features.
        _, with_tools = A.build_input(
            "make a new folder", tools)
        _, without_tools = A.build_input(
            "make a new folder", [])
        self.assertEqual(with_tools.shape, without_tools.shape)
        self.assertGreater(numeric.shape[0], 60)
        self.assertFalse((with_tools == without_tools).all())
        # no offered tools still yields a fixed-width feature vector
        _, empty = A.build_input("hello", [])
        self.assertEqual(empty.shape[0], numeric.shape[0])

    def test_agent_verdict_helper_is_opt_in_and_uses_schema_gate(self):
        from organ import head_registry  # noqa: F401
        import bfcl_mt_agent as MT
        agent = object.__new__(MT.MultiTurnAgent)
        agent.catalogue = {"ls": object()}
        with mock.patch.dict(os.environ, {"REBAR_ACTIONABILITY_HEAD": "0"},
                             clear=False):
            self.assertIsNone(agent._actionability_verdict("list files"))
        target = {"action": "clarify", "capability": "missing_method",
                  "action_probs": {"clarify": 0.9},
                  "capability_probs": {"missing_method": 0.9}}
        with mock.patch.dict(os.environ, {"REBAR_ACTIONABILITY_HEAD": "1"},
                             clear=False), \
                mock.patch.object(A, "classify", return_value=target):
            self.assertEqual(agent._actionability_verdict("make a folder"), target)

    def test_head_is_opt_in_in_registry_unless_explicitly_forced(self):
        from organ import head_registry as H
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(H.head_enabled("actionability_head"))
        with mock.patch.dict(os.environ,
                             {"REBAR_ACTIONABILITY_HEAD": "1"}, clear=True):
            self.assertTrue(H.head_enabled("actionability_head"))


if __name__ == "__main__":
    unittest.main()
