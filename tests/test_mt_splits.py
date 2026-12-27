import unittest

from training.build_mt_splits import classify, _rename_row


def _fn(name):
    return {"name": name, "description": "Do " + name,
            "parameters": {"type": "object", "properties": {},
                           "required": []}}


def _row(names, calls=()):
    return {"source": "open-single", "query": "use " + ",".join(names),
            "functions": [_fn(n) for n in names],
            "calls": [{"name": c, "args": {}} for c in calls]}


class SplitTests(unittest.TestCase):
    def test_classify_is_deterministic_and_covers_all(self):
        rows = [_row(["read_file"]), _row(["write_file"]),
                _row(["list_items", "write_file"],
                     calls=["list_items", "write_file"])]
        first = classify(rows)
        second = classify(rows)
        self.assertEqual(sum(len(v) for v in first.values()), len(rows))
        self.assertEqual({k: len(v) for k, v in first.items()},
                         {k: len(v) for k, v in second.items()})
        self.assertTrue(all(k in first for k in (
            "in_family", "composition_ood", "schema_ood")))

    def test_rename_maps_functions_calls_and_query(self):
        row = _row(["read_file"], calls=["read_file"])
        out = _rename_row(row)
        old = "read_file"
        new = out["functions"][0]["name"]
        self.assertTrue(new.startswith("op_"))
        self.assertNotEqual(old, new)
        self.assertEqual(out["calls"][0]["name"], new)
        self.assertIn(new, out["query"])
        self.assertNotIn(old, out["query"])
        self.assertEqual(row["calls"][0]["name"], old)


if __name__ == "__main__":
    unittest.main()
