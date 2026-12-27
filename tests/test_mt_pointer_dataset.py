import json
import tempfile
import unittest
from pathlib import Path

from training.build_mt_pointer_dataset import (
    enrich_row,
    ledger_text,
    select_candidates,
    transform_rows,
)
from training.function_planner_data import build_example


def _row(mode="call", calls=None):
    functions = [
        {"name": "place_order", "description": "Place a stock order",
         "parameters": {"type": "object", "properties": {
             "symbol": {"type": "string"}, "amount": {"type": "integer"}}}},
        {"name": "get_order_details", "description": "Get order details",
         "parameters": {"type": "object", "properties": {
             "order_id": {"type": "integer"}}, "required": ["order_id"]}},
        {"name": "get_stock_info", "description": "Get stock info",
         "parameters": {"type": "object", "properties": {
             "symbol": {"type": "string"}}}},
    ]
    return {
        "query": "User: Please check my latest Zeta Corp order",
        "functions": functions,
        "calls": calls if calls is not None else [
            {"name": "get_order_details", "args": {"order_id": 12446}}],
        "mode": mode,
        "state": {
            "turn": 3,
            "tool_history": [{
                "name": "place_order", "turn": 2,
                "args": {"symbol": "ZETA", "amount": 50},
                "result": '{"order_id": 12446, "ok": true}',
            }],
            "recent_results": [{"order_id": 12446}],
            "last_method": "place_order",
        },
    }


class PointerDatasetBuilderTest(unittest.TestCase):
    def test_enrich_adds_ledger_provenance_and_no_double_user_prefix(self):
        enriched = enrich_row(_row())
        self.assertTrue(enriched["query"].startswith("Typed state ledger"))
        self.assertIn("User: Please check my latest Zeta Corp order",
                      enriched["query"])
        self.assertNotIn("User: User:", enriched["query"])
        self.assertTrue(enriched["ledger_spans"])
        first = enriched["ledger_spans"][0]
        # The created ID is emitted before the inputs.
        self.assertEqual(first["key"], "order_id")
        self.assertEqual(str(first["value"]), "12446")
        self.assertEqual(first["type"], "id")
        self.assertEqual(first["produced_by"], "place_order")
        self.assertEqual(first["source_turn"], 2)
        self.assertEqual(first["age"], 1)
        self.assertEqual(first["recency_rank"], 1)
        self.assertIn("recency_rank=1", ledger_text(enriched["ledger_spans"]))

    def test_candidates_force_gold_for_training(self):
        row = _row()
        candidates, meta = select_candidates(
            row, row["functions"], row["calls"], "call", k=1,
            use_e5=False, force_gold=True)
        self.assertEqual([f["name"] for f in candidates],
                         ["get_order_details"])
        self.assertTrue(meta["gold_in_candidates"])
        self.assertFalse(meta["gold_in_topk"])

    def test_transform_keeps_nocall_and_ask_modes(self):
        rows = [
            _row(),
            {"query": "User: Hello there", "functions": _row()["functions"],
             "calls": [], "mode": "direct", "state": {"turn": 1}},
            {"query": "User: I need a service you do not offer",
             "functions": _row()["functions"], "calls": [],
             "mode": "need_method", "state": {"turn": 1}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            out, stats = transform_rows(
                [str(path)], k=3, use_e5=False, force_gold=True,
                filter_bfcl=False)
        self.assertEqual(len(out), 3)
        self.assertEqual(stats["kept"], 3)
        names = [row["mode_name"] for row in out]
        self.assertEqual(names, ["call", "no_call", "missing_function"])
        self.assertEqual([row["mode_target"] for row in out], [0, 2, 3])
        self.assertEqual(out[1]["calls"], [])
        self.assertTrue(out[0]["ledger_spans"])

    def test_source_target_marks_ledger_pointer(self):
        from transformers import AutoTokenizer
        row = _row()
        row["ledger_range"] = [0, 0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            out, _stats = transform_rows(
                [str(path)], k=3, use_e5=False, force_gold=True,
                filter_bfcl=False)
        tokenizer = AutoTokenizer.from_pretrained(
            str(Path(__file__).resolve().parents[1]
                / ".cache" / "modernbert-base"))
        ex = build_example(out[0], tokenizer, max_length=2048,
                           max_tools=3, max_params=4, max_calls=2,
                           max_spans=2, max_actions=8)
        self.assertIsNotNone(ex)
        tools = [fn["name"] for fn in out[0]["functions"]]
        ti = tools.index("get_order_details")
        pnames = ex["meta"]["param_names"][ti]
        pi = pnames.index("order_id")
        self.assertEqual(int(ex["source_target"][ti, 0, pi]), 1)


if __name__ == "__main__":
    unittest.main()
