import unittest

from model.schema_call_decoder import parse_calls_text, _valid_calls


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


if __name__ == "__main__":
    unittest.main()
