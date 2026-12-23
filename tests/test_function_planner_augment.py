"""Unit tests for the planner augmentation pipeline."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from model.function_planner import coerce_value
from training.function_planner_augment import (
    augment_binding_row,
    augment_no_call_row,
    augment_selection_row,
    build_augmented,
    combine_rows,
    int_to_words,
    number_to_words,
    write_families,
)


def _fn(name="set_limit", desc="Set the limit.", props=None, required=None):
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "properties": props or {"limit": {"type": "integer"}},
            "required": required or [],
        },
    }


class NumberWordsTest(unittest.TestCase):
    def test_int_to_words(self):
        self.assertEqual(int_to_words(0), "zero")
        self.assertEqual(int_to_words(17), "seventeen")
        self.assertEqual(int_to_words(250), "two hundred and fifty")
        self.assertEqual(int_to_words(12000), "twelve thousand")
        self.assertEqual(int_to_words(1500000), "one million five hundred thousand")

    def test_variants_normalise_back(self):
        for value in (5, 250, 12000, 1500000):
            variants = number_to_words(value)
            self.assertTrue(variants)
            for text in variants:
                self.assertEqual(coerce_value(text, {"type": "integer"}), value)


class BindingAugmentTest(unittest.TestCase):
    def _row(self, query, gold, decl=None):
        return {
            "query": query,
            "functions": [_fn(props={"limit": decl or {"type": "integer"}})],
            "calls": [{"name": "set_limit", "args": {"limit": gold}}],
        }

    def test_variant_keeps_canonical_gold(self):
        row = self._row("set the limit to 250", 250)
        out = augment_binding_row(row, random.Random(0))
        self.assertTrue(out)
        for variant in out:
            self.assertEqual(variant["calls"], row["calls"])
            self.assertNotEqual(variant["query"], row["query"])
            self.assertNotIn("250", variant["query"])
            self.assertEqual(
                coerce_value("two hundred and fifty", {"type": "integer"}),
                250)

    def test_date_variant_only_when_canonical(self):
        decl = {"type": "string", "description": "the date"}
        iso = self._row("meeting on 2026-12-24", "2026-12-24", decl)
        out = augment_binding_row(iso, random.Random(1))
        self.assertTrue(any("December" in v["query"] for v in out))
        prose = self._row("meeting on December 24, 2026", "December 24, 2026",
                          decl)
        out2 = augment_binding_row(prose, random.Random(1))
        # coerce() canonicalises to ISO, so prose gold cannot stay consistent
        self.assertFalse(out2)

    def test_boolean_variant(self):
        row = {
            "query": "enable notifications",
            "functions": [_fn(props={"enabled": {"type": "boolean"}})],
            "calls": [{"name": "set_limit", "args": {"enabled": True}}],
        }
        # No literal True in the query: nothing to transform.
        self.assertEqual(augment_binding_row(row, random.Random(0)), [])
        row["query"] = "set enabled to true"
        out = augment_binding_row(row, random.Random(0))
        self.assertTrue(any("yes" in v["query"] or "course" in v["query"]
                            for v in out))


class SelectionAugmentTest(unittest.TestCase):
    def test_siblings_fill_menu_and_keep_gold(self):
        row = {"query": "set the limit", "functions": [_fn()],
               "calls": [{"name": "set_limit", "args": {"limit": 5}}]}
        out = augment_selection_row(row, random.Random(3), max_tools=8)
        self.assertTrue(out)
        for variant in out:
            names = [f["name"] for f in variant["functions"]]
            self.assertLessEqual(len(names), 8)
            self.assertEqual(len(names), len(set(names)))
            self.assertIn("set_limit", names)
            self.assertEqual(variant["calls"], row["calls"])


class CombineTest(unittest.TestCase):
    def test_two_single_calls_merge(self):
        a = {"query": "set the limit to 5", "functions": [_fn()],
             "calls": [{"name": "set_limit", "args": {"limit": 5}}]}
        b = {"query": "get the weather",
             "functions": [_fn("get_weather", props={"city": {"type": "string"}})],
             "calls": [{"name": "get_weather", "args": {"city": "Paris"}}]}
        merged = combine_rows(a, b, random.Random(0))
        self.assertIsNotNone(merged)
        self.assertEqual(len(merged["calls"]), 2)
        self.assertLessEqual(len(merged["functions"]), 8)
        self.assertIn("Also,", merged["query"])

    def test_tool_overflow_refused(self):
        a = {"query": "a", "functions": [_fn("t%d" % i) for i in range(7)],
             "calls": [{"name": "t0", "args": {}}]}
        b = {"query": "b", "functions": [_fn("u%d" % i) for i in range(3)],
             "calls": [{"name": "u0", "args": {}}]}
        self.assertIsNone(combine_rows(a, b, random.Random(0)))


class NoCallTest(unittest.TestCase):
    def test_menus_do_not_share_content_words(self):
        row = {"query": "write a haiku about the ocean", "functions": [],
               "calls": []}
        pool = [
            _fn("ocean_wave", desc="Ocean wave height."),
            _fn("send_email", desc="Send a message."),
            _fn("calc_tax", desc="Compute sales tax."),
        ]
        out = augment_no_call_row(row, pool, random.Random(2), variants=20)
        self.assertTrue(out)
        qwords = {"write", "haiku", "ocean"}
        for variant in out:
            self.assertEqual(variant["calls"], [])
            for fn in variant["functions"]:
                text = (fn["name"] + " " + fn["description"]).lower()
                self.assertFalse(any(w in text for w in qwords))


class BuildAndWriteTest(unittest.TestCase):
    def test_build_and_write(self):
        rows = [
            {"query": "set the limit to 250", "functions": [_fn()],
             "calls": [{"name": "set_limit", "args": {"limit": 250}}]},
            {"query": "what is the weather", "functions": [],
             "calls": []},
        ]
        rng = random.Random(0)
        families = build_augmented(rows, rng, binding_per_row=2,
                                   selection_per_row=1, multicall=0,
                                   no_call=2)
        self.assertIn("binding", families)
        self.assertTrue(families["binding"])
        with tempfile.TemporaryDirectory() as tmp:
            counts = write_families(families, tmp)
            self.assertEqual(set(counts), {"binding", "selection",
                                           "multicall", "nocall"})
            path = Path(tmp) / "planner_aug_binding.jsonl"
            line = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(set(line), {"query", "functions", "calls"})


if __name__ == "__main__":
    unittest.main()
