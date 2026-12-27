import unittest

from training.augment_missing_function import augment_row


class MissingFunctionAugmentationTest(unittest.TestCase):
    def test_removes_target_and_labels_missing_function(self):
        row = {
            "query": "check the weather",
            "functions": [{"name": "get_weather"}, {"name": "get_time"}],
            "calls": [{"name": "get_weather", "args": {"city": "Oslo"}}],
            "mode": "call", "mode_target": 0, "source": "open",
        }
        out = augment_row(row, {"bfcl_tool"})
        self.assertEqual(out["calls"], [])
        self.assertEqual(out["mode"], "missing_function")
        self.assertEqual(out["mode_target"], 3)
        self.assertEqual(out["missing_tools"], ["get_weather"])
        self.assertEqual([f["name"] for f in out["functions"]], ["get_time"])
        self.assertEqual(out["source"], "open+missing-function")

    def test_skips_unmapped_or_empty_after_removal(self):
        row = {"functions": [{"name": "only"}],
               "calls": [{"name": "only", "args": {}}]}
        self.assertIsNone(augment_row(row))
        row["calls"] = [{"name": "missing", "args": {}}]
        self.assertIsNone(augment_row(row))

    def test_bfcl_name_overlap_filtered(self):
        row = {"functions": [{"name": "a"}, {"name": "bfcl_tool"}],
               "calls": [{"name": "a", "args": {}}]}
        self.assertIsNone(augment_row(row, {"bfcl_tool"}))


if __name__ == "__main__":
    unittest.main()
