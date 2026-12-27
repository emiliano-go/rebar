import types
import unittest
from unittest import mock

from organ.mt_dry_run import filter_calls


class _World:
    def __init__(self, invalid_schema):
        self.invalid_schema = set(invalid_schema)

    def get(self, name):
        return object()

    def validate_call(self, name, args):
        return types.SimpleNamespace(ok=name not in self.invalid_schema)


class _Agent:
    catalogue = {}

    def replay(self, calls):
        results = []
        for call in calls:
            if call.name == "exec_bad":
                results.append("Error during execution: bad")
            else:
                results.append({"ok": True})
        return results, {}


def _call(name, args=None):
    return types.SimpleNamespace(name=name, args=args or {})


class DryRunVerifierTest(unittest.TestCase):
    def test_drops_schema_and_execution_failures_and_keeps_order(self):
        calls = [_call("good"), _call("schema_bad"), _call("exec_bad"),
                 _call("good2")]
        world = _World({"schema_bad"})
        with mock.patch("organ.mt_dry_run.SchemaWorld.from_offered",
                        return_value=world):
            kept, report = filter_calls(_Agent(), calls)
        self.assertEqual([c.name for c in kept], ["good", "good2"])
        self.assertEqual(report["dropped_schema"], 1)
        self.assertEqual(report["dropped_exec"], 1)
        self.assertEqual(report["kept"], 2)

    def test_empty_calls_are_safe(self):
        world = _World(set())
        with mock.patch("organ.mt_dry_run.SchemaWorld.from_offered",
                        return_value=world):
            kept, report = filter_calls(_Agent(), [])
        self.assertEqual(kept, [])
        self.assertEqual(report["checked"], 0)


if __name__ == "__main__":
    unittest.main()
