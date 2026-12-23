"""Unit tests for the schema-conditioned function-calling head."""
import unittest

import numpy as np

from organ.function_call_head import SchemaFunctionCallHead


class FakeBackend:
    def embed_tool_text(self, text, prefix_id=0):
        # deterministic small vector based on text length and a few markers
        v = np.zeros(4, dtype=np.float32)
        v[0] = 1.0 if "weather" in text.lower() else 0.0
        v[1] = 1.0 if "flight" in text.lower() else 0.0
        v[2] = 1.0 if "restaurant" in text.lower() else 0.0
        v[3] = 0.1
        return v.tolist()


class FunctionCallHeadTest(unittest.TestCase):
    def test_rank_and_shortlist(self):
        head = SchemaFunctionCallHead(backend=FakeBackend())
        specs = {
            "get_weather": {
                "name": "get_weather",
                "description": "weather forecast",
                "parameters": {"properties": {"city": {"type": "string"}}},
            },
            "find_flight": {
                "name": "find_flight",
                "description": "flight search",
                "parameters": {"properties": {"city": {"type": "string"}}},
            },
        }
        ranked = head.rank("weather tomorrow", specs)
        self.assertEqual(ranked[0][0], "get_weather")
        self.assertEqual(head.shortlist("flight to Rome", specs, 1), ["find_flight"])

    def test_projection_applied(self):
        proj = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
        head = SchemaFunctionCallHead(backend=FakeBackend(), projection=proj)
        q = head.embed_query("weather")
        self.assertEqual(float(q[0]), 1.0)
        self.assertEqual(float(q[1]), 0.0)

    def test_schema_text_has_types_and_required_marker(self):
        from organ.function_call_head import _schema_text

        text = _schema_text("x", {
            "name": "x",
            "description": "desc",
            "parameters": {
                "properties": {"city": {"type": "string"}, "n": {"type": "integer", "enum": [1, 2]}},
                "required": ["city"],
            },
        })
        self.assertIn("city:string*", text)
        self.assertIn("n:integer[1|2]", text)

    def test_argument_head_prefers_typed_anchored_candidate(self):
        from organ.function_call_head import SchemaArgumentHead

        head = SchemaArgumentHead()
        candidates = [
            {"kind": "temporal", "value": "tomorrow", "start": 0, "end": 8, "score": 3.0},
            {"kind": "number", "value": 12, "start": 20, "end": 22, "score": 4.0},
        ]
        decl = {"type": "integer", "description": "number of nights"}
        ranked = head.rank("Book for 12 nights tomorrow", "nights", decl, candidates, True)
        self.assertEqual(ranked[0][1]["value"], 12)


if __name__ == "__main__":
    unittest.main()
