import unittest

from bfcl_mt_agent import Method
from organ.mt_value_inventory import resolve_calls_args


class ValueInventoryTests(unittest.TestCase):
    def test_repeated_city_tool_consumes_successive_values(self):
        method = Method({
            "name": "get_zipcode_based_on_city",
            "description": "Get zip code for a city.",
            "parameters": {"properties": {
                "city": {"type": "string",
                         "description": "The city name."}}},
        })
        args = resolve_calls_args(
            [method, method],
            "What is the zipcode of San Francisco and Rivermist?")
        self.assertEqual(args, [{"city": "San Francisco"},
                                {"city": "Rivermist"}])


if __name__ == "__main__":
    unittest.main()
