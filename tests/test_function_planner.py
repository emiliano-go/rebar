"""Unit tests for the function planner head, targets and decoding."""
import unittest

import torch

from model.function_planner import (
    FunctionPlannerConfig,
    FunctionPlannerHead,
    _best_span,
    _masked_max,
    char_span_to_tokens,
    coerce_value,
    decode_planner_calls,
    encode_planner_source,
    locate_value_span,
    planner_loss,
    type_family,
    value_action_loss,
    values_equal,
)
from training.function_planner_data import (
    build_example,
    canonical_value_text,
    collate_examples,
    decompose_value_actions,
)
from training.function_planner_eval import _container_hit, grade_bfcl, grade_savant


class FakeTokenizer:
    """One token per character; offsets are character positions."""

    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(ch) % 50) for ch in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = self.encode(text)
        return {
            "input_ids": ids,
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


WEATHER = {
    "name": "get_weather",
    "description": "Weather for a city.",
    "parameters": {
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "metric": {"type": "boolean", "enum": [True, False]},
        },
        "required": ["city"],
    },
}


class EncodeTest(unittest.TestCase):
    def test_query_and_tool_param_spans(self):
        enc = encode_planner_source(
            FakeTokenizer(), "weather in Paris for 2 days", [WEATHER],
            max_length=256)
        self.assertEqual(enc["query_start"], 1)
        self.assertEqual(enc["query_end"],
                         1 + len("[TASK: CALL] User: weather in Paris for 2 days"))
        self.assertEqual(len(enc["tools"]), 1)
        self.assertIsNotNone(enc["tool_spans"][0])
        spans = enc["param_spans"][0]
        self.assertEqual(len(spans), 3)
        self.assertTrue(all(s is not None for s in spans))
        # spans are inside the tool span and ordered
        a, b = enc["tool_spans"][0]
        self.assertTrue(all(a <= s < e <= b for s, e in spans))
        self.assertEqual(enc["input_ids"][0], FakeTokenizer.cls_token_id)
        self.assertEqual(enc["input_ids"][-1], FakeTokenizer.sep_token_id)

    def test_truncation_reports(self):
        enc = encode_planner_source(
            FakeTokenizer(), "x" * 400, [WEATHER], max_length=64)
        self.assertTrue(enc["truncated"])
        self.assertLessEqual(len(enc["input_ids"]), 64)


class SpanTest(unittest.TestCase):
    def test_locate_number_forms(self):
        text = "spend 12,000 dollars over 3 years"
        self.assertEqual(locate_value_span(text, 12000), (6, 12))
        self.assertEqual(locate_value_span(text, 3), (26, 27))

    def test_locate_skips_used(self):
        text = "play 45 minutes then 45 more"
        first = locate_value_span(text, 45)
        second = locate_value_span(text, 45, {first})
        self.assertNotEqual(first, second)

    def test_locate_list_region(self):
        text = "mix 1, 2 and 3 cups together"
        span = locate_value_span(text, [1, 2, 3])
        self.assertEqual(text[span[0]:span[1]], "1, 2 and 3")

    def test_char_span_to_tokens(self):
        offsets = [(0, 2), (2, 5), (5, 9)]
        self.assertEqual(char_span_to_tokens(offsets, (3, 8)), (1, 2))
        self.assertIsNone(char_span_to_tokens(offsets, (20, 22)))


class CoerceTest(unittest.TestCase):
    def test_integer_from_words_and_digits(self):
        self.assertEqual(coerce_value("2", {"type": "integer"}), 2)
        self.assertEqual(coerce_value("five", {"type": "integer"}), 5)
        self.assertEqual(coerce_value("twenty five", {"type": "integer"}), 25)

    def test_boolean(self):
        self.assertIs(coerce_value("yes", {"type": "boolean"}), True)
        self.assertIs(coerce_value("no", {"type": "boolean"}), False)

    def test_enum(self):
        self.assertEqual(
            coerce_value("celsius", {"type": "string",
                                     "enum": ["Celsius", "Fahrenheit"]}),
            "Celsius")

    def test_array(self):
        self.assertEqual(
            coerce_value("1, 2, 3", {"type": "array",
                                     "items": {"type": "integer"}}),
            [1, 2, 3])

    def test_values_equal(self):
        self.assertTrue(values_equal("5", 5, {"type": "integer"}))
        self.assertTrue(values_equal("Paris", "paris"))
        self.assertFalse(values_equal("5", 6))


class ValueActionTest(unittest.TestCase):
    def test_decompose_reorders_fragments_by_query_position(self):
        gold = "2026-12-24"
        query = "meeting on 24 December 2026"
        fragments, actions = decompose_value_actions(gold, query, 4, 12)
        # Span indices are query order, so the action sequence reconstructs
        # the canonical value by copying them back in gold order.
        positions = [query.find(f) for f in fragments]
        self.assertEqual(positions, sorted(positions))
        from model.function_planner import _action_text
        self.assertEqual(_action_text(actions, fragments, 4), gold)

    def test_canonical_text(self):
        self.assertEqual(canonical_value_text(True), "true")
        self.assertEqual(canonical_value_text([1, 2]), "[1, 2]")
        self.assertEqual(canonical_value_text({"a": 1}), '{"a": 1}')

    def test_build_example_supervises_action_sequence(self):
        row = {
            "query": "add apples and bananas to the basket",
            "functions": [{
                "name": "add_items",
                "parameters": {"properties": {
                    "items": {"type": "array", "items": {"type": "string"}}}},
            }],
            "calls": [{"name": "add_items",
                       "args": {"items": ["apples", "bananas"]}}],
        }
        ex = build_example(row, FakeTokenizer(), max_length=256,
                           max_spans=4, max_actions=12)
        self.assertTrue((ex["action_target"] != -100).any())
        self.assertEqual(int((ex["span_gate"][0, 0, 0] > 0).sum()), 2)

    def test_undecomposable_value_gets_no_actions(self):
        row = {"query": "use the path for the report",
               "functions": [{"name": "f", "parameters": {"properties": {
                   "path": {"type": "string"}}}}],
               "calls": [{"name": "f",
                          "args": {"path": "/tmp/report.json"}}]}
        ex = build_example(row, FakeTokenizer(), max_length=256,
                           max_spans=4, max_actions=12)
        self.assertTrue((ex["action_target"] == -100).all())


class HeadTest(unittest.TestCase):
    def _batch(self, B=2, S=24, T=3, P=4):
        g = torch.Generator().manual_seed(0)
        enc = torch.randn(B, S, 16, generator=g)
        query = torch.zeros(B, S, dtype=torch.bool)
        query[:, 2:12] = True
        tool_mask = torch.zeros(B, T, S)
        starts = (12, 17, 21)
        for t in range(T):
            a = starts[t % 3]
            tool_mask[:, t, a:min(S, a + 4)] = 1
        param_mask = torch.zeros(B, T, P, S)
        param_mask[:, :, 0, 12:14] = 1
        param_mask[:, :, 1, 14:17] = 1
        return enc, query, tool_mask, param_mask

    def test_forward_shapes(self):
        cfg = FunctionPlannerConfig(enc_dim=16, hidden=32, param_dim=8,
                                    span_dim=16, max_calls=2, max_spans=1)
        head = FunctionPlannerHead(cfg)
        enc, query, tool_mask, param_mask = self._batch()
        out = head(
            enc_hidden=enc, query_mask=query, tool_mask=tool_mask,
            param_token_mask=param_mask,
            param_type=torch.zeros(2, 3, 4, dtype=torch.long),
            param_required=torch.ones(2, 3, 4, dtype=torch.long))
        self.assertEqual(out["tool_logits"].shape, (2, 3))
        self.assertEqual(out["active_logits"].shape, (2, 3, 2))
        self.assertEqual(out["presence_logits"].shape, (2, 3, 2, 4))
        self.assertEqual(out["start_logits"].shape, (2, 3, 2, 4, 24))

    def test_masked_max_empty_rows_stay_finite(self):
        x = torch.randn(2, 5, 8)
        mask = torch.zeros(2, 3, 5)
        mask[:, 0, 1:3] = 1
        out = _masked_max(x, mask)
        self.assertEqual(out.shape, (2, 3, 8))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(out[:, 1].abs().sum()), 0.0)

    def test_forward_with_hidden_not_matching_pool_width(self):
        # Guards the mean+max pooling projection: hidden must not be assumed
        # equal to 2 * enc_dim (the real config is 384 vs 1536).
        cfg = FunctionPlannerConfig(enc_dim=16, hidden=24, param_dim=8,
                                    span_dim=12, max_calls=2)
        head = FunctionPlannerHead(cfg)
        enc, query, tool_mask, param_mask = self._batch()
        out = head(
            enc_hidden=enc, query_mask=query, tool_mask=tool_mask,
            param_token_mask=param_mask,
            param_type=torch.zeros(2, 3, 4, dtype=torch.long),
            param_required=torch.ones(2, 3, 4, dtype=torch.long))
        self.assertEqual(out["tool_logits"].shape, (2, 3))

    def test_loss_backprops(self):
        cfg = FunctionPlannerConfig(enc_dim=16, hidden=32, param_dim=8,
                                    span_dim=16, max_calls=2)
        head = FunctionPlannerHead(cfg)
        enc, query, tool_mask, param_mask = self._batch()
        out = head(
            enc_hidden=enc, query_mask=query, tool_mask=tool_mask,
            param_token_mask=param_mask,
            param_type=torch.zeros(2, 3, 4, dtype=torch.long),
            param_required=torch.ones(2, 3, 4, dtype=torch.long))
        active = torch.zeros(2, 3, 2)
        active[:, :, 0] = 1
        active_mask = torch.ones(2, 3, 2)
        presence = torch.zeros(2, 3, 2, 4)
        presence[:, :, 0, 0] = 1
        presence_mask = torch.ones(2, 3, 2, 4)
        span_start = torch.full((2, 3, 2, 4), -100, dtype=torch.long)
        span_end = torch.full((2, 3, 2, 4), -100, dtype=torch.long)
        span_start[:, :, 0, 0] = 4
        span_end[:, :, 0, 0] = 6
        losses = planner_loss(out, active, active_mask, presence,
                              presence_mask, span_start, span_end, query)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        self.assertIsNotNone(head.tool_mlp[0].weight.grad)

    def test_decode_enum_completion_fills_unbound_arg(self):
        cfg = FunctionPlannerConfig(enc_dim=16, hidden=32, param_dim=8,
                                    span_dim=16, max_calls=2)
        head = FunctionPlannerHead(cfg)
        enc, query, tool_mask, param_mask = self._batch(B=1, T=1)
        out = head(
            enc_hidden=enc, query_mask=query, tool_mask=tool_mask,
            param_token_mask=param_mask,
            param_type=torch.zeros(1, 1, 4, dtype=torch.long),
            param_required=torch.ones(1, 1, 4, dtype=torch.long))
        out["active_logits"] = torch.full_like(out["active_logits"], 10.0)
        out["active_logits"][:, :, 1] = -10.0
        out["presence_logits"] = torch.full_like(
            out["presence_logits"], -10.0)
        out["presence_logits"][:, :, 0, 2] = 10.0
        out["start_logits"] = torch.zeros_like(out["start_logits"])
        out["end_logits"] = torch.zeros_like(out["end_logits"])
        out["enum_logits"] = torch.full_like(out["enum_logits"], -10.0)
        out["enum_logits"][:, :, 0, 2, 0] = 10.0
        out["bool_logits"] = torch.full_like(out["bool_logits"], -10.0)
        meta = [{
            "tools": [WEATHER], "query_start": 1, "query_end": 20,
            "query_text": "[TASK: CALL] User: weather in Paris",
            "query_offsets": [(i, i + 1) for i in range(40)],
            "param_names": [["city", "days", "metric"]],
            "param_enums": [[[], [], [True, False]]],
            "param_families": [[type_family({"type": "string"}),
                                type_family({"type": "integer"}),
                                type_family({"type": "boolean"})]],
        }]
        calls = decode_planner_calls(out, meta)
        self.assertEqual(len(calls[0]), 1)
        self.assertIs(calls[0][0]["get_weather"].get("metric"), True)

    def test_best_span_respects_order(self):
        start = torch.tensor([-1.0, 5.0, 1.0])
        end = torch.tensor([-5.0, 0.0, 2.0])
        self.assertEqual(_best_span(start, end), (1, 2))

    def test_decode_produces_call(self):
        cfg = FunctionPlannerConfig(enc_dim=16, hidden=32, param_dim=8,
                                    span_dim=16, max_calls=2)
        head = FunctionPlannerHead(cfg)
        enc, query, tool_mask, param_mask = self._batch(B=1, T=1)
        out = head(
            enc_hidden=enc, query_mask=query, tool_mask=tool_mask,
            param_token_mask=param_mask,
            param_type=torch.zeros(1, 1, 4, dtype=torch.long),
            param_required=torch.ones(1, 1, 4, dtype=torch.long))
        out["active_logits"] = torch.full_like(out["active_logits"], 10.0)
        out["active_logits"][:, :, 1] = -10.0
        out["presence_logits"] = torch.full_like(out["presence_logits"], -10.0)
        out["presence_logits"][:, :, 0, 0] = 10.0
        out["start_logits"] = torch.zeros_like(out["start_logits"])
        out["end_logits"] = torch.zeros_like(out["end_logits"])
        out["span_gate_logits"] = torch.full_like(
            out["span_gate_logits"], 10.0)
        out["start_logits"][:, :, 0, 0, 0, 3] = 10.0
        out["end_logits"][:, :, 0, 0, 0, 5] = 10.0
        meta = [{
            "tools": [WEATHER], "query_start": 1, "query_end": 20,
            "query_text": "[TASK: CALL] User: weather in Paris for 2 days",
            "query_offsets": [(i, i + 1) for i in range(30)],
        }]
        calls = decode_planner_calls(out, meta)
        self.assertEqual(len(calls[0]), 1)
        self.assertIn("get_weather", calls[0][0])


class DataTargetTest(unittest.TestCase):
    def test_build_example_targets(self):
        row = {
            "query": "weather in Paris for 2 days, metric please",
            "functions": [WEATHER],
            "calls": [{"name": "get_weather",
                       "args": {"city": "Paris", "days": 2, "metric": True}}],
        }
        ex = build_example(row, FakeTokenizer(), max_length=256,
                           max_calls=2)
        self.assertIsNotNone(ex)
        self.assertEqual(float(ex["active"][0, 0]), 1.0)
        self.assertEqual(float(ex["active"][0, 1]), 0.0)
        self.assertEqual(float(ex["active_mask"][0, 0]), 1.0)
        self.assertEqual(float(ex["active_mask"][0, 1]), 1.0)
        self.assertEqual(float(ex["presence"][0, 0, 0]), 1.0)
        self.assertGreaterEqual(int(ex["span_start"][0, 0, 0, 0]), 1)
        self.assertGreaterEqual(int(ex["span_end"][0, 0, 0, 0]), int(
            ex["span_start"][0, 0, 0, 0]))
        # boolean True is located through the word 'metric'? No: it must be
        # honest - the word 'please' is not a boolean mention.
        self.assertEqual(ex["stats"]["bound_args"], 2)

    def test_value_completion_targets(self):
        row = {
            "query": "weather in Paris for 2 days, metric",
            "functions": [WEATHER],
            "calls": [{"name": "get_weather",
                       "args": {"city": "Paris", "days": 2, "metric": True}}],
        }
        ex = build_example(row, FakeTokenizer(), max_length=256, max_calls=2)
        # metric is the third parameter; its enum is [True, False].
        self.assertEqual(int(ex["enum_target"][0, 0, 2]), 0)
        self.assertEqual(int(ex["bool_target"][0, 0, 2]), 1)
        # Non-enum, non-boolean params carry no value-completion target.
        self.assertEqual(int(ex["enum_target"][0, 0, 0]), -100)
        self.assertEqual(int(ex["bool_target"][0, 0, 0]), -100)

    def test_absent_optional_enum_predicts_none(self):
        row = {"query": "weather in Paris", "functions": [WEATHER],
               "calls": [{"name": "get_weather", "args": {"city": "Paris"}}]}
        ex = build_example(row, FakeTokenizer(), max_length=256, max_calls=2)
        self.assertEqual(int(ex["enum_target"][0, 0, 2]), 2)  # none class
        self.assertEqual(int(ex["bool_target"][0, 0, 2]), -100)

    def test_collate_shapes(self):
        rows = [
            {"query": "weather in Paris", "functions": [WEATHER],
             "calls": [{"name": "get_weather", "args": {"city": "Paris"}}]},
            {"query": "weather in Rome for 3 days", "functions": [WEATHER],
             "calls": [{"name": "get_weather",
                        "args": {"city": "Rome", "days": 3}}]},
        ]
        examples = [build_example(r, FakeTokenizer(), max_calls=2) for r in rows]
        batch = collate_examples(examples)
        self.assertEqual(batch["active"].shape, (2, 1, 2))
        self.assertEqual(batch["param_token_mask"].shape[0:3], (2, 1, 3))
        self.assertEqual(batch["span_start"].shape, (2, 1, 2, 3, 4))
        self.assertEqual(len(batch["meta"]), 2)


class GradeTest(unittest.TestCase):
    def test_bfcl_accepted_values_and_optional_omission(self):
        gold = [{"get_weather": {"city": ["Paris"], "days": ["", 2]}}]
        pred = [{"get_weather": {"city": "paris"}}]
        g = grade_bfcl(pred, gold)
        self.assertTrue(g["call_ok"])
        self.assertEqual(g["args_hit"], 2)

    def test_bfcl_wrong_value(self):
        gold = [{"get_weather": {"city": ["Paris"]}}]
        pred = [{"get_weather": {"city": "Rome"}}]
        g = grade_bfcl(pred, gold)
        self.assertFalse(g["call_ok"])
        self.assertEqual(g["args_hit"], 0)

    def test_savant_strict(self):
        tools = [WEATHER]
        gold = [{"get_weather": {"city": "Paris", "days": 2}}]
        good = [{"get_weather": {"city": "Paris", "days": 2}}]
        bad = [{"get_weather": {"city": "Paris", "days": 3}}]
        self.assertTrue(grade_savant(good, gold, tools)["call_ok"])
        self.assertFalse(grade_savant(bad, gold, tools)["call_ok"])

    def test_container_hit(self):
        self.assertTrue(_container_hit({"a": ["x"]}, {"a": "x"}))
        self.assertTrue(_container_hit(["x"], "x"))
        self.assertFalse(_container_hit(["x"], "y"))


if __name__ == "__main__":
    unittest.main()
