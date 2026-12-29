"""Regression tests for open-data reranker preparation."""
from __future__ import annotations

import random
import unittest

from training.train_tool_reranker import _prepare_row


class RerankerDataTest(unittest.TestCase):
    def test_controller_calls_use_name_and_become_positives(self):
        row = {
            "query": "check the weather in Paris",
            "functions": [
                {"name": "get_weather", "description": "check weather"},
                {"name": "get_time", "description": "tell time"},
            ],
            "calls": [{"name": "get_weather", "args": {"city": "Paris"}}],
        }
        item = _prepare_row(row, random.Random(17))
        self.assertIsNotNone(item)
        positives = [t["name"] for t, y in zip(item["tools"], item["labels"])
                     if y > 0]
        self.assertEqual(positives, ["get_weather"])
        self.assertIn("get_time", [t["name"] for t in item["tools"]])


if __name__ == "__main__":
    unittest.main()
