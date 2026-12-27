import unittest
from types import SimpleNamespace

from bfcl_mt_agent import Call, Method
from organ.mt_probe import discover, resolve_calls


class _Env:
    def __init__(self):
        self.calls = []
    def execute(self, calls):
        self.calls.extend(calls)
        return ['{"matches": ["./projects/deep_folder/config.py"]}']


class ProbeTests(unittest.TestCase):
    def test_observed_find_resolves_directory_navigation(self):
        cat = {
            "find": Method({"name": "find", "description": "Find files.",
                            "parameters": {"properties": {
                                "path": {"type": "string"},
                                "name": {"type": "string"}}}}),
            "cd": Method({"name": "cd", "description": "Change directory.",
                          "parameters": {"properties": {
                              "folder": {"type": "string"}}}}),
            "tail": Method({"name": "tail", "description": "Display lines.",
                            "parameters": {"properties": {
                                "file_name": {"type": "string"},
                                "lines": {"type": "integer"}}}}),
        }
        agent = SimpleNamespace(env=_Env(), catalogue=cat,
                                _note_execution=lambda call, result: None)
        text = "Find the last line of 'config.py'."
        probe = discover(agent, text)
        self.assertEqual(probe["matches"], ["./projects/deep_folder/config.py"])
        calls = resolve_calls(agent, text,
                              [Call("tail", {"file_name": "config.py",
                                             "lines": 1})], probe)
        self.assertEqual([c.render() for c in calls], [
            "cd(folder='projects')",
            "cd(folder='deep_folder')",
            "tail(file_name='config.py', lines=1)",
        ])


if __name__ == "__main__":
    unittest.main()
