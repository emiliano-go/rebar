import unittest

from organ.mt_schema_world import SchemaWorld, split_call, tool_card


class SchemaWorldTests(unittest.TestCase):
    def test_tool_card_normalizes_and_classifies(self):
        read = tool_card({
            "name": "list_items",
            "description": "List items in a collection",
            "parameters": {"type": "dict", "properties": {
                "limit": {"type": "integer"},
                "kind": {"type": "string", "enum": ["a", "b"]},
            }, "required": ["kind"]},
            "returns": {"items": "array"},
        })
        write = tool_card({
            "name": "create_item",
            "description": "Create an item",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string"},
            }, "required": ["name"]},
        })
        self.assertTrue(read.read_only)
        self.assertFalse(read.mutating)
        self.assertTrue(write.mutating)
        self.assertEqual(read.required, ("kind",))
        self.assertEqual(read.output_fields, ("items",))
        self.assertNotEqual(read.signature, write.signature)

    def test_validate_call_reports_contract_errors(self):
        world = SchemaWorld.from_offered({
            "list_items": {
                "description": "List items",
                "parameters": {"type": "dict", "properties": {
                    "limit": {"type": "integer"},
                    "kind": {"type": "string", "enum": ["a", "b"]},
                }, "required": ["kind"]},
            }
        })
        good = world.validate_call("list_items", {"kind": "a", "limit": 2})
        self.assertTrue(good.ok)
        missing = world.validate_call("list_items", {"limit": 2})
        self.assertIn("missing_required", missing.codes())
        bad = world.validate_call("list_items", {
            "limit": "two", "kind": "z", "extra": 1})
        codes = set(bad.codes())
        self.assertIn("unknown_arg", codes)
        self.assertIn("type_mismatch", codes)
        self.assertIn("enum_mismatch", codes)
        self.assertEqual(world.validate_calls([
            "list_items(kind='a', limit=1)"]).ok, True)
        self.assertIn("unknown_tool",
                      world.validate_call("missing", {}).codes())
        name, args = split_call("list_items(kind='a', limit=1)")
        self.assertEqual((name, args),
                         ("list_items", {"kind": "a", "limit": 1}))
        self.assertFalse(world.validate_call(
            "list_items", {"kind": "a", "limit": True}).ok)

    def test_generic_read_names_and_deferred_refs(self):
        cat = tool_card({"name": "cat", "description": "file tool",
                         "parameters": {"type": "object", "properties": {
                             "file_name": {"type": "string"}},
                             "required": ["file_name"]}})
        mv = tool_card({"name": "mv", "description": "file tool",
                        "parameters": {"type": "object", "properties": {
                            "source": {"type": "string"}},
                            "required": ["source"]}})
        self.assertTrue(cat.read_only)
        self.assertFalse(mv.read_only)

        class Ref:
            def resolve(self, results):
                return "x"

        world = SchemaWorld.from_offered([{
            "name": "cat", "description": "file tool",
            "parameters": {"type": "object", "properties": {
                "file_name": {"type": "string"}},
                "required": ["file_name"]}}])
        self.assertTrue(world.validate_call(
            "cat", {"file_name": Ref()}).ok)


if __name__ == "__main__":
    unittest.main()
