import json
import tempfile
import unittest
from pathlib import Path

from training.train_mt_dialogue_rl import (
    build_episodes, load_function_library)


class DialogueRLDataTest(unittest.TestCase):
    def test_library_and_episode_construction(self):
        rows = [
            {"source": "open-single",
             "query": "User: get the weather in Paris",
             "functions": [{"name": "get_weather",
                            "description": "Get weather",
                            "parameters": {"type": "object",
                                           "properties": {
                                               "city": {"type": "string"}},
                                           "required": ["city"]}}],
             "calls": [{"name": "get_weather",
                        "args": {"city": "Paris"}}],
             "mode": "call"},
            {"source": "open-single",
             "query": "User: tell me a joke",
             "functions": [{"name": "get_weather",
                            "description": "Get weather",
                            "parameters": {"type": "object",
                                           "properties": {
                                               "city": {"type": "string"}},
                                           "required": ["city"]}}],
             "calls": [], "mode": "direct"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            functions, direct = load_function_library(
                [str(path)], eval_data="", limit=100)
        self.assertEqual([f["name"] for f in functions], ["get_weather"])
        self.assertEqual(len(direct), 1)
        episodes = build_episodes(
            functions, direct, count=2, depth=1, direct_count=1, seed=5)
        self.assertEqual(len(episodes), 3)
        self.assertEqual(episodes[-1][0]["calls"], [])
        self.assertEqual(episodes[-1][0]["mode"], "direct")


if __name__ == "__main__":
    unittest.main()
