import unittest

from model.schema_call_decoder import (
    _valid_calls,
    build_source,
    encode_source,
    parse_calls_text,
    tool_block,
)


class SchemaCallParserTest(unittest.TestCase):
    def test_dotted_function_names_and_literals(self):
        text = (
            "<call> math.factorial(number=5) </call> "
            "<call> calc.sum(values=[1, 2], exact=True) </call>"
        )
        calls = parse_calls_text(text)
        self.assertEqual(calls, [
            {"math.factorial": {"number": 5}},
            {"calc.sum": {"values": [1, 2], "exact": True}},
        ])
        specs = {
            "math.factorial": ({"parameters": {"properties": {"number": {}}}},),
            "calc.sum": ({"parameters": {"properties": {
                "values": {}, "exact": {}}}},),
        }
        self.assertTrue(_valid_calls(calls, specs))

    def test_invalid_blocks_are_ignored(self):
        self.assertEqual(parse_calls_text("not a call"), [])
        self.assertEqual(parse_calls_text("<call> fn(x=unknown) </call>"), [])
        self.assertEqual(parse_calls_text("<call> <none> </call>"), [])

    def test_compact_tool_indices_resolve(self):
        names = ["get_weather", "math.factorial"]
        text = (
            "<call> @0(location='Paris') </call> "
            "<call> @1(number=5) </call>"
        )
        self.assertEqual(parse_calls_text(text, tool_names=names), [
            {"get_weather": {"location": "Paris"}},
            {"math.factorial": {"number": 5}},
        ])
        # Out-of-range indices and unresolved indices are dropped, not guessed.
        self.assertEqual(parse_calls_text("<call> @2(x=1) </call>", tool_names=names), [])
        self.assertEqual(parse_calls_text("<call> @0(x=1) </call>"), [])

    def test_dotted_name_and_index_share_the_parser(self):
        names = ["math.factorial"]
        self.assertEqual(
            parse_calls_text("<call> math.factorial(number=5) </call>", tool_names=names),
            [{"math.factorial": {"number": 5}}],
        )
        self.assertEqual(
            parse_calls_text("<call> @0(number=5) </call>", tool_names=names),
            [{"math.factorial": {"number": 5}}],
        )

    def test_indexed_tool_block_numbers_in_offered_order(self):
        tools = [
            {"name": "b_tool", "description": "second"},
            {"name": "a_tool", "description": "first"},
        ]
        block = tool_block(tools, indexed=True)
        self.assertTrue(block.startswith("@0 b_tool"), block)
        self.assertIn("@1 a_tool", block)
        self.assertIn("@0 b_tool", build_source("q", tools, indexed=True))

    def test_encode_source_splits_query_and_schema_spans(self):
        class FakeTokenizer:
            cls_token_id = 1
            sep_token_id = 2

            def encode(self, text, add_special_tokens=False):
                return [3 + (ord(ch) % 5) for ch in text]

        tools = [{"name": "fn", "parameters": {"properties": {"a": {"type": "string"}}}}]
        encoded = encode_source(FakeTokenizer(), "hello", tools, indexed=True)
        self.assertEqual(encoded["input_ids"][0], 1)   # CLS
        self.assertEqual(encoded["input_ids"][-1], 2)  # SEP
        self.assertEqual(sum(encoded["copy_source_mask"]), encoded["query_tokens"])
        self.assertEqual(encoded["copy_source_mask"][0], 0)
        self.assertEqual(encoded["copy_source_mask"][-1], 0)
        # The query span is exactly the prefix before the schema span.
        q_len = len("[TASK: CALL] User: hello")
        self.assertEqual(encoded["query_tokens"], q_len)
        self.assertFalse(encoded["truncated"])


if __name__ == "__main__":
    unittest.main()
