import unittest
from types import SimpleNamespace

from bfcl_mt_agent import Method
from organ.mt_file_loop import plan


class _Env:
    def execute(self, calls):
        return ['{"diff_lines": "- old\\n+ new"}']


class FileLoopTests(unittest.TestCase):
    def test_observed_diff_then_write_new_file(self):
        cat = {
            "diff": Method({"name": "diff", "description": "Compare files.",
                            "parameters": {"properties": {
                                "file_name1": {"type": "string"},
                                "file_name2": {"type": "string"}}}}),
            "touch": Method({"name": "touch", "description": "Create file.",
                             "parameters": {"properties": {
                                 "file_name": {"type": "string"}}}}),
            "echo": Method({"name": "echo", "description": "Write content.",
                            "parameters": {"properties": {
                                "content": {"type": "string"},
                                "file_name": {"type": "string"}}}}),
        }
        agent = SimpleNamespace(env=_Env(), catalogue=cat,
                                _mt_observed_matches=[
                                    "./projects/deep_folder/config.py",
                                    "./projects/deep_folder/real_config.py",
                                ])
        calls = plan(agent,
                     "Store the differences of the two file in a new file call diff.txt.",
                     [])
        self.assertEqual([c.name for c in calls], ["diff", "touch", "echo"])
        self.assertEqual(calls[0].args, {"file_name1": "config.py",
                                         "file_name2": "real_config.py"})
        self.assertEqual(calls[1].args, {"file_name": "diff.txt"})
        self.assertEqual(calls[2].args, {"content": "- old\n+ new",
                                         "file_name": "diff.txt"})


if __name__ == "__main__":
    unittest.main()
