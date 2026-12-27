import types
import unittest
from unittest import mock

from organ.mt_verified_decode import (
    drop_unbound_required,
    has_evidence,
    verified_calls,
)


def _method(name, description="", required=(), properties=None):
    return types.SimpleNamespace(
        name=name, description=description,
        required=tuple(required), properties=dict(properties or {}))


class _Agent:
    def __init__(self):
        self.catalogue = {
            "bad": _method("bad", "calculate bad thing", ("x",)),
            "good": _method("good", "calculate good thing", ("x",)),
        }

    def method(self, name):
        return self.catalogue.get(name)

    def _state_bind_args(self, method, args):
        if "x" in method.required:
            return {"x": "from_state"}
        return dict(args or {})

    def _bind_with_organ(self, method, text, partial=None):
        return dict(partial or {})

    def _named_values(self, method, text):
        return {}


class VerifiedDecodeTest(unittest.TestCase):
    def test_first_verifier_accepted_candidate_wins(self):
        agent = _Agent()
        calls = []

        def fake_filter(agent, candidates):
            calls.append([c.name for c in candidates])
            if candidates[0].name == "bad":
                return [], {"dropped_schema": 1, "dropped_exec": 0}
            return list(candidates), {"dropped_schema": 0, "dropped_exec": 0}

        with mock.patch(
                "organ.mt_verified_decode.filter_calls", fake_filter):
            kept, report = verified_calls(
                agent, "please calculate good thing",
                candidates=["bad", "good"])
        self.assertEqual([c.name for c in kept], ["good"])
        self.assertEqual(calls, [["bad"], ["good"]])
        self.assertEqual(report["chosen"], "good")
        self.assertEqual(report["dropped_schema"], 1)

    def test_stopword_only_query_has_no_evidence(self):
        agent = _Agent()
        self.assertFalse(has_evidence("please do this", agent.method("good")))
        self.assertTrue(has_evidence("calculate the value", agent.method("good")))

    def test_drop_unbound_required_keeps_complete_calls(self):
        agent = _Agent()
        incomplete = types.SimpleNamespace(name="good", args={})
        complete = types.SimpleNamespace(name="good", args={"x": "value"})
        kept, report = drop_unbound_required(agent, [incomplete, complete])
        self.assertEqual([c.args for c in kept], [{"x": "value"}])
        self.assertEqual(report["kept"], 1)
        self.assertEqual(report["dropped"][0]["missing"], ["x"])


if __name__ == "__main__":
    unittest.main()
